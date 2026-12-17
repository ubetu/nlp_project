"""E5: head and LoRA fine-tuning of FRIDA Decisions on RuSentNE (run in Colab).

Subcommands: prepare, smoke, extract, cv, select, refit, evaluate, report.
All artifacts live under runs/e5/<run-id>/; the large feature cache lives
under runs/e5-cache/ so run archives stay small.
"""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from frida_e2_search import CLASSES, fit_weights, metrics
from frida_zeroshot import (
    CHUNK_SIZE,
    LABELS,
    MODEL,
    QUESTION_E1B,
    REVISION,
    aligned_prefix_length,
    encode,
    request,
    score_batch,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/rusentne"
RUNS = ROOT / "runs/e5"
CACHE = ROOT / "runs/e5-cache"
SPLITS = {"train": "train_data.csv", "validation": "validation_data_labeled.csv"}
EXPECTED_ROWS = {"train": 6637, "validation": 2845}
EXPECTED_FOLD_SIZES = sorted([2214, 2211, 2212])
EXPECTED_GROUPS = 3716
VARIANTS = ("e5a", "e5b", "e5c")
E5A_LRS = (1e-4, 3e-4, 1e-3)
HEAD_UNITS = 2048
LORA_RANK = 8
LORA_ALPHA = 16
LORA_SCALE = LORA_ALPHA / LORA_RANK
LORA_LR = 1e-4
SEED = 42
BATCH_MENTIONS = 4
EXTRACT_BATCH = 16
LONG_TOKENS = 216  # E5c starts at 2 mentions above this length
BLOCK = 64  # length-sorted shuffle blocks
TOL = {"atol": 0.02, "rtol": 0.02}
# Published validation results (FRIDA.md), percent.
REFERENCE = {"e1b": 43.78, "e2": 47.55, "e3b_dynamic": (48.39, 58.29)}
E3B_DIR = Path(__file__).resolve().parent / "frida_e3b_dynamic"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash():
    here = Path(__file__).resolve().parent
    return hashlib.sha256(
        (here / "frida_e5.py").read_bytes() + (here / "frida_zeroshot.py").read_bytes()
    ).hexdigest()


def library_versions():
    import sklearn
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def run_dir(run_id):
    if not run_id or any(c in run_id for c in "/\\"):
        raise ValueError("--run-id must be a single name without path separators")
    return RUNS / run_id


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # keep the original suffix last: np.save/np.savez append ".npy" otherwise
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def write_json(path, payload):
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(payload, indent=2) + "\n"))


def read_json(path):
    return json.loads(Path(path).read_text())


class Status:
    """Per-stage status persisted in runs/e5/<run-id>/status.json."""

    def __init__(self, run_id):
        self.path = run_dir(run_id) / "status.json"
        self.data = read_json(self.path) if self.path.exists() else {}

    def get(self, stage):
        return self.data.get(stage, {})

    def start(self, stage, digest):
        self.data[stage] = {"status": "running", "hash": digest, "updated": time.time()}
        write_json(self.path, self.data)

    def set(self, stage, status, **extra):
        entry = self.data.setdefault(stage, {"status": status})
        entry.update(status=status, updated=time.time(), **extra)
        write_json(self.path, self.data)

    def done(self, stage, digest):
        entry = self.get(stage)
        return entry.get("status") == "done" and entry.get("hash") == digest


class Logger:
    def __init__(self, every=25.0):
        self.every = every
        self.last = time.time()

    def __call__(self, message, force=False):
        now = time.time()
        if force or now - self.last >= self.every:
            print(message, flush=True)
            self.last = now


def load_split(split):
    return pd.read_csv(DATA / SPLITS[split], sep="\t", keep_default_na=False)


def check_rows(data, split):
    if len(data) != EXPECTED_ROWS[split]:
        raise ValueError(f"{split}: expected {EXPECTED_ROWS[split]} rows, got {len(data)}")
    for row in data.itertuples():
        request(row, QUESTION_E1B)  # validates the entity span


def sentence_groups(frame):
    return frame.sentence.str.casefold().str.split().str.join(" ").to_numpy()


def _split_folds(train, n_folds, seed):
    splitter = StratifiedGroupKFold(
        n_splits=n_folds, shuffle=True, random_state=seed
    )
    groups = sentence_groups(train)
    assignment = np.full(len(train), -1, dtype=int)
    for fold, (_, holdout) in enumerate(splitter.split(train, train.label, groups)):
        if (assignment[holdout] != -1).any():
            raise ValueError("Fold overlap")
        assignment[holdout] = fold
    if (assignment < 0).any():
        raise ValueError("Rows missing from folds")
    return assignment


def build_folds(train, n_folds, seed):
    assignment = _split_folds(train, n_folds, seed)
    groups = sentence_groups(train)
    if len(set(groups)) != EXPECTED_GROUPS:
        raise ValueError(f"Expected {EXPECTED_GROUPS} groups, got {len(set(groups))}")
    sizes = sorted([(assignment == f).sum() for f in range(n_folds)])
    if sizes != EXPECTED_FOLD_SIZES:
        raise ValueError(f"Unexpected fold sizes {sizes}")
    for group in set(groups):
        if len({assignment[i] for i in np.nonzero(groups == group)[0]}) != 1:
            raise ValueError("Sentence split across folds")
    return assignment


def stage_prepare(args):
    run = run_dir(args.run_id)
    digest = hashlib.sha256(
        json.dumps(
            [sha256(DATA / SPLITS[s]) for s in SPLITS] + [code_hash()], sort_keys=True
        ).encode()
    ).hexdigest()
    status = Status(args.run_id)
    if status.done("prepare", digest) and (run / "folds.tsv").exists():
        print("prepare: already done", flush=True)
        return
    train, val = load_split("train"), load_split("validation")
    check_rows(train, "train")
    check_rows(val, "validation")
    assignment = build_folds(train, args.folds, args.seed)
    atomic_write(
        run / "folds.tsv",
        lambda tmp: pd.DataFrame({"row_id": np.arange(len(train)), "fold": assignment}).to_csv(
            tmp, sep="\t", index=False
        ),
    )
    write_json(
        run / "prepare.json",
        {
            "run_id": args.run_id,
            "folds": args.folds,
            "seed": args.seed,
            "groups": len(set(sentence_groups(train))),
            "fold_sizes": np.array([(assignment == f).sum() for f in range(args.folds)]).tolist(),
            "data_sha256": {s: sha256(DATA / SPLITS[s]) for s in SPLITS},
            "code_sha256": code_hash(),
            "libraries": library_versions(),
        },
    )
    status.set("prepare", "done", hash=digest)
    print(f"prepare: done, fold sizes {np.bincount(assignment).tolist()}", flush=True)


# ---------------------------------------------------------------- model / LoRA


def load_model(device="cuda"):
    from transformers import pipeline

    decide = pipeline(
        "decision",
        model=MODEL,
        revision=REVISION,
        trust_remote_code=True,
        dtype=torch.float16,
        device=device,
    )
    if decide.model.head.weight.dtype != torch.float32:
        raise ValueError("Head must stay FP32")
    decide.model.requires_grad_(False)
    return decide


def find_targets(model, variant):
    names = [name for name, _ in model.named_modules()]
    full = [n for n in names if n.endswith("q_proj")]
    linear = [n for n in names if n.endswith("in_proj_qkv")]
    if variant == "e5b":
        targets = [m for name in full[:4] for m in (name, name[: -len("q_proj")] + "v_proj")]
    else:
        targets = [m for name in full[:4] for m in (name, name[: -len("q_proj")] + "v_proj")]
        targets += [
            m
            for name in linear[:12]
            for m in (name, name[: -len("in_proj_qkv")] + "out_proj")
        ]
    for name in targets:
        module = model.get_submodule(name)
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"{name} is not Linear")
    return targets


class LoraLinear(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.A = torch.nn.Linear(base.in_features, LORA_RANK, bias=False)
        self.B = torch.nn.Linear(LORA_RANK, base.out_features, bias=False)
        torch.nn.init.zeros_(self.B.weight)
        self.to(base.weight.device)

    def forward(self, x):
        delta = self.B(self.A(x.float()))
        return self.base(x) + (LORA_SCALE * delta).to(x.dtype)


def inject_lora(model, variant):
    targets = find_targets(model, variant)
    for name in targets:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, LoraLinear(parent.get_submodule(attr)))
    return targets


def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def head_of(model):
    model.head.float().requires_grad_(True)
    return model.head


@torch.inference_mode()
def extract_features(model, sequences, pad_id, *, prefix_cache=True):
    """Mirror score_batch but return FP32 last-token features [3B, 2048]."""
    lengths = torch.tensor([len(s) for s in sequences])
    ids = pad_sequence([torch.as_tensor(s, dtype=torch.long) for s in sequences], batch_first=True, padding_value=pad_id)
    split = aligned_prefix_length(ids, int(lengths.min())) if prefix_cache else 0
    if split:
        prefix = ids[:: len(LABELS), :split].contiguous().to(model.device)
        state = model.backbone(input_ids=prefix, use_cache=True).cache
        indices = torch.arange(len(prefix), device=model.device)
        state.reorder_cache(indices.repeat_interleave(len(LABELS)))
        tail = ids[:, split:].contiguous().to(model.device)
        hidden = model.backbone(input_ids=tail, cache=state, use_cache=True).last_hidden_state
    else:
        hidden = model.backbone(input_ids=ids.to(model.device), use_cache=False).last_hidden_state
    last = lengths.to(model.device) - split - 1
    rows = torch.arange(len(sequences), device=model.device)
    return hidden[rows, last].float()


def probs_from_features(model, features):
    logits = model.head(features).reshape(-1, len(LABELS))
    return logits.softmax(-1).cpu()


def encode_all(decide, data, log):
    queries = data.drop(columns="label")
    items = [request(row, QUESTION_E1B) for row in queries.itertuples()]
    from functools import cache

    encoded = [encode(decide, items[0])]
    decide.tokenizer.get_vocab = cache(decide.tokenizer.get_vocab)
    for i, item in enumerate(items[1:], start=1):
        encoded.append(encode(decide, item))
        if i % 500 == 0:
            log(f"tokenized {i}/{len(items) - 1}", force=True)
    return encoded


def save_encodings(path, encoded):
    flat, starts = [], [0]
    for row in encoded:
        for seq in row:
            flat.append(np.asarray(seq, dtype=np.int32))
            starts.append(starts[-1] + len(seq))
    atomic_write(
        path,
        lambda tmp: np.savez_compressed(
            tmp, flat=np.concatenate(flat), starts=np.asarray(starts, dtype=np.int64)
        ),
    )


def load_encodings(path):
    with np.load(path) as data:
        flat, starts = data["flat"], data["starts"]
    n = (len(starts) - 1) // len(LABELS)
    return [
        [flat[starts[i * len(LABELS) + j] : starts[i * len(LABELS) + j + 1]].tolist() for j in range(len(LABELS))]
        for i in range(n)
    ]


def sorted_order(encoded):
    return np.argsort([max(map(len, row)) for row in encoded], kind="stable")


def batch_plan(order, batch_size, block=BLOCK):
    """Length-sorted blocks, shuffled per epoch by the caller's RNG."""
    blocks = [order[i : i + block] for i in range(0, len(order), block)]
    return [list(b) for b in blocks]


def stage_extract(args):
    run_dir(args.run_id)
    split = args.split
    data = load_split(split)
    check_rows(data, split)
    manifest_path = CACHE / f"manifest-{split}.json"
    digest = hashlib.sha256(
        json.dumps(
            {
                "data": sha256(DATA / SPLITS[split]),
                "code": code_hash(),
                "question": QUESTION_E1B["instructions"],
                "revision": REVISION,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    features_path = CACHE / f"features-{split}.npy"
    encoded_path = CACHE / f"encoded-{split}.npz"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["digest"] == digest and features_path.exists() and encoded_path.exists():
            print(f"extract {split}: cache valid, skip", flush=True)
            return
        raise ValueError(f"extract {split}: stale cache, remove {manifest_path}")
    log = Logger()
    decide = load_model()
    model = decide.model
    head = head_of(model)
    atomic_write(
        CACHE / "head-init.npz",
        lambda tmp: np.savez(
            tmp, weight=head.weight.detach().float().cpu().numpy(), bias=head.bias.detach().float().cpu().numpy()
        ),
    )
    encoded = encode_all(decide, data, log)
    save_encodings(encoded_path, encoded)
    order = sorted_order(encoded)
    pad_id = decide.tokenizer.pad_token_id
    features = np.empty((len(data), len(LABELS), HEAD_UNITS), dtype=np.float32)
    agreement = {}
    batches = [order[i : i + EXTRACT_BATCH] for i in range(0, len(order), EXTRACT_BATCH)]
    longest = max(batches, key=lambda b: max(len(s) for i in b for s in encoded[i]))
    for start, indices in enumerate(batches):
        sequences = [s for i in indices for s in encoded[i]]
        feats = extract_features(model, sequences, pad_id, prefix_cache=True)
        features[indices] = feats.reshape(-1, len(LABELS), HEAD_UNITS).cpu().numpy()
        if start == 0 or indices is longest:
            plain = extract_features(model, sequences, pad_id, prefix_cache=False)
            with torch.inference_mode():
                cached_p = probs_from_features(model, feats)
                plain_p = probs_from_features(model, plain)
            diff = (cached_p - plain_p).abs().max().item()
            flips = int((cached_p.argmax(1) != plain_p.argmax(1)).sum())
            agreement["max_abs_diff"] = diff
            agreement["argmax_flips"] = flips
            torch.testing.assert_close(cached_p, plain_p, **TOL)
            log(f"extract {split}: batch {start} cache check |Δp|={diff:.4f} flips={flips}", force=True)
        if features.shape[0] and start % 20 == 0:
            log(f"extract {split}: batch {start + 1}/{len(batches)}", force=True)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite features")
    atomic_write(features_path, lambda tmp: np.save(tmp, features))
    write_json(
        manifest_path,
        {
            "digest": digest,
            "split": split,
            "rows": len(data),
            "data_sha256": sha256(DATA / SPLITS[split]),
            "code_sha256": code_hash(),
            "revision": REVISION,
            "class_order": list(CLASSES),
            "dtype": "float32",
            "prefix_cache": CHUNK_SIZE,
            "agreement": agreement,
            "libraries": library_versions(),
        },
    )
    print(f"extract {split}: done {features.shape} agreement={agreement}", flush=True)


# ---------------------------------------------------------------- folds / cache IO


def load_folds(run):
    frame = pd.read_csv(run / "folds.tsv", sep="\t", keep_default_na=False)
    if not np.array_equal(frame.row_id.to_numpy(), np.arange(len(frame))):
        raise ValueError("folds.tsv row_id mismatch")
    return frame.fold.to_numpy()


def load_features(split):
    path = CACHE / f"features-{split}.npy"
    manifest = read_json(CACHE / f"manifest-{split}.json")
    array = np.load(path, mmap_mode="r")
    if array.shape != (EXPECTED_ROWS[split], len(LABELS), HEAD_UNITS):
        raise ValueError(f"Corrupt feature cache for {split}: {array.shape}")
    if not np.isfinite(np.asarray(array[:8])).all():
        raise ValueError(f"Corrupt feature cache for {split}: non-finite head")
    return np.asarray(array, dtype=np.float32), manifest


def load_head_init():
    with np.load(CACHE / "head-init.npz") as data:
        return torch.from_numpy(data["weight"]), torch.from_numpy(data["bias"])


def make_head(device):
    weight, bias = load_head_init()
    head = torch.nn.Linear(HEAD_UNITS, 1).to(device)
    with torch.no_grad():
        head.weight.copy_(weight.to(device))
        head.bias.copy_(bias.to(device))
    head.float().requires_grad_(True)
    return head


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- E5a head training


def head_probs(head, features):
    with torch.no_grad():
        x = torch.from_numpy(features).to(next(head.parameters()).device)
        logits = head(x).reshape(-1, len(LABELS))
        return logits.softmax(-1).cpu().numpy()


def fit_head(features, labels, lr, epochs, dev=None):
    """Head-only training on cached features, one AdamW across epochs."""
    dev = dev or device()
    head = make_head(dev)
    x = torch.from_numpy(features).to(dev)
    y = torch.from_numpy(labels + 1).to(dev)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0)
    for epoch in range(1, epochs + 1):
        generator = torch.Generator(device=dev).manual_seed(SEED + epoch)
        for start in range(0, len(features), 128):
            batch = torch.randperm(len(features), generator=generator, device=dev)[:128]
            optimizer.zero_grad()
            logits = head(x[batch]).reshape(-1, len(LABELS))
            loss = torch.nn.functional.cross_entropy(logits, y[batch])
            loss.backward()
            optimizer.step()
    return head


def stage_cv_e5a(args):
    run = run_dir(args.run_id)
    folds = load_folds(run)
    features, manifest = load_features("train")
    train_index = np.nonzero(folds != args.fold)[0]
    holdout = np.nonzero(folds == args.fold)[0]
    labels = load_split("train").label.to_numpy()
    fold_dir = run / "e5a" / f"fold{args.fold}"
    digest = hashlib.sha256(
        json.dumps([manifest["digest"], args.fold, args.epochs], sort_keys=True).encode()
    ).hexdigest()
    status = Status(args.run_id)
    stage = f"cv-e5a-fold{args.fold}"
    if status.done(stage, digest):
        print(f"{stage}: already done", flush=True)
        return
    status.start(stage, digest)
    dev = device()
    x = torch.from_numpy(features[train_index]).to(dev)
    y = torch.from_numpy(labels[train_index] + 1).to(dev)
    for lr in E5A_LRS:
        lr_dir = fold_dir / f"lr{lr:g}"
        head = make_head(dev)  # every configuration starts from the original head
        atomic_write(
            lr_dir / "epoch0.npy",
            lambda tmp, h=head: np.save(tmp, head_probs(h, features[holdout])),
        )
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0)
        for epoch in range(1, args.epochs + 1):
            generator = torch.Generator(device=dev).manual_seed(SEED + epoch)
            for start in range(0, len(train_index), 128):
                batch = torch.randperm(len(train_index), generator=generator, device=dev)[:128]
                optimizer.zero_grad()
                logits = head(x[batch]).reshape(-1, len(LABELS))
                loss = torch.nn.functional.cross_entropy(logits, y[batch])
                loss.backward()
                optimizer.step()
            atomic_write(
                lr_dir / f"epoch{epoch}.npy",
                lambda tmp, h=head: np.save(tmp, head_probs(h, features[holdout])),
            )
            print(f"e5a fold{args.fold} lr{lr:g} epoch{epoch} loss {loss.item():.4f}", flush=True)
    status.set(stage, "done", hash=digest)


# ---------------------------------------------------------------- LoRA training


def lora_batch_rule(variant, sequences):
    if variant == "e5c" and max(map(len, sequences)) > LONG_TOKENS:
        return 2
    return BATCH_MENTIONS


def epoch_order(encoded, epoch, rng_seed):
    order = sorted_order(encoded)
    blocks = batch_plan(order, BATCH_MENTIONS)
    rng = np.random.default_rng(rng_seed)
    rng.shuffle(blocks)
    for block in blocks:
        rng.shuffle(block)
    return np.concatenate(blocks)


def lora_step(model, head, scaler, sequences, labels, pad_id):
    """One microbatch forward/backward; loss normalized to the 4-mention batch."""
    ids = pad_sequence([torch.as_tensor(s, dtype=torch.long) for s in sequences], batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(s) for s in sequences], device=ids.device)
    hidden = model.backbone(input_ids=ids.to(model.device), use_cache=False).last_hidden_state
    rows = torch.arange(ids.size(0), device=ids.device)
    feats = hidden[rows, lengths - 1].float().reshape(-1, len(LABELS), HEAD_UNITS)
    logits = head(feats.reshape(-1, HEAD_UNITS)).squeeze(-1).reshape(-1, len(LABELS))
    y = torch.from_numpy(labels).to(logits.device).long() + 1
    loss = torch.nn.functional.cross_entropy(logits, y) * (
        len(sequences) / (BATCH_MENTIONS * len(LABELS))
    )
    (scaler.scale(loss) if scaler else loss).backward()
    return loss.item()


def finish_step(optimizer, scaler, trainable, log):
    if scaler:
        scaler.unscale_(optimizer)
    total = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    if not torch.isfinite(total):
        optimizer.zero_grad(set_to_none=True)
        if scaler:
            scaler.update()
        log("lora: skipped update (non-finite grads)", force=True)
        return True
    optimizer.step()
    if scaler:
        scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return False


def save_lora_checkpoint(path, model, head, optimizer, scaler, state):
    adapters = {
        name: {
            "A": module.A.weight.detach().cpu().clone(),
            "B": module.B.weight.detach().cpu().clone(),
        }
        for name, module in model.named_modules()
        if isinstance(module, LoraLinear)
    }
    payload = {
        "head": {k: v.cpu() for k, v in head.state_dict().items()},
        "adapters": adapters,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "epoch": state["epoch"],
        "next_batch": state["next_batch"],
        "steps_done": state["steps_done"],
        "batch_order": state["batch_order"],
        "rng": {
            "python": __import__("random").getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    atomic_write(path, lambda tmp: torch.save(payload, tmp))


def load_lora_checkpoint(path, model, head, optimizer=None, scaler=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        head.load_state_dict({k: v.to(next(head.parameters()).device) for k, v in payload["head"].items()})
        for name, module in model.named_modules():
            if isinstance(module, LoraLinear):
                module.A.weight.copy_(payload["adapters"][name]["A"].to(module.A.weight))
                module.B.weight.copy_(payload["adapters"][name]["B"].to(module.B.weight))
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scaler and payload["scaler"]:
        scaler.load_state_dict(payload["scaler"])
    return payload


@torch.inference_mode()
def eval_probs(model, encoded_rows, pad_id, batch=EXTRACT_BATCH):
    out = np.empty((len(encoded_rows), len(LABELS)), dtype=np.float32)
    order = sorted(range(len(encoded_rows)), key=lambda i: max(map(len, encoded_rows[i])))
    for start in range(0, len(order), batch):
        indices = order[start : start + batch]
        sequences = [s for i in indices for s in encoded_rows[i]]
        feats = extract_features(model, sequences, pad_id, prefix_cache=False)
        with torch.inference_mode():
            out[indices] = probs_from_features(model, feats).reshape(-1, len(LABELS)).numpy()
    return out


def train_lora(args, variant, encoded, labels, holdout_encoded, fold_dir, stage, digest, epochs, max_steps, resume):
    run = run_dir(args.run_id)
    status = Status(args.run_id)
    config = {
        "variant": variant,
        "rank": LORA_RANK,
        "alpha": LORA_ALPHA,
        "scale": LORA_SCALE,
        "lr": LORA_LR,
        "seed": SEED,
        "batch": BATCH_MENTIONS,
        "digest": digest,
        "folds_sha256": sha256(run / "folds.tsv"),
        "code_sha256": code_hash(),
    }
    write_json(fold_dir / "config.json", config)
    if status.done(stage, digest):
        print(f"{stage}: already done", flush=True)
        return
    log = Logger()
    decide = load_model()
    model = decide.model
    targets = inject_lora(model, variant)
    config["targets"] = targets
    head = head_of(model)
    trainable = trainable_parameters(model)
    pad_id = decide.tokenizer.pad_token_id
    print(
        f"{stage}: trainable params {sum(p.numel() for p in trainable)}, "
        f"adapter modules {len(targets)}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(trainable, lr=LORA_LR, weight_decay=0)
    # fp16 backward through the reference linear-attention kernels overflows at
    # the default 65536 loss scale; keep a fixed modest scale instead.
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0, growth_interval=10_000_000) if torch.cuda.is_available() else None
    ckpt = fold_dir / "last.pt"
    state = {"epoch": 1, "next_batch": 0, "steps_done": 0, "batch_order": None}
    if resume and ckpt.exists():
        payload = load_lora_checkpoint(ckpt, model, head, optimizer, scaler)
        state.update({k: payload[k] for k in ("epoch", "next_batch", "steps_done", "batch_order")})
        random.setstate(payload["rng"]["python"])
        np.random.set_state(payload["rng"]["numpy"])
        torch.set_rng_state(payload["rng"]["torch_cpu"])
        if payload["rng"]["torch_cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(payload["rng"]["torch_cuda"])
        print(
            f"{stage}: resumed epoch {state['epoch']} batch {state['next_batch']} "
            f"steps {state['steps_done']}",
            flush=True,
        )
    status.start(stage, digest)
    call_steps = 0
    started = time.time()
    for epoch in range(state["epoch"], epochs + 1):
        if state["batch_order"] is None:
            state["batch_order"] = epoch_order(encoded, epoch, SEED + epoch)
            state["next_batch"] = 0
        order = state["batch_order"]
        batches = [order[i : i + BATCH_MENTIONS] for i in range(0, len(order), BATCH_MENTIONS)]
        losses = []
        retry_micro = None
        while state["next_batch"] < len(batches):
            b = state["next_batch"]
            indices = batches[b]
            micro = retry_micro or lora_batch_rule(variant, [s for i in indices for s in encoded[i]])
            parts = [indices[j : j + micro] for j in range(0, len(indices), micro)]
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            try:
                for part in parts:
                    batch_loss += lora_step(
                        model, head, scaler,
                        [s for i in part for s in encoded[i]], labels[part], pad_id,
                    )
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if micro == 1:
                    raise
                retry_micro = max(1, micro // 2)
                log(f"lora: OOM, retry batch {b} with micro={retry_micro}", force=True)
                continue
            finish_step(optimizer, scaler, trainable, log)
            losses.append(batch_loss)
            retry_micro = None
            state["next_batch"] = b + 1
            state["steps_done"] += 1
            call_steps += 1
            if state["steps_done"] % 100 == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
                log(
                    f"{stage} epoch{epoch} batch {state['next_batch']}/{len(batches)} "
                    f"loss {np.mean(losses[-20:]):.4f} mem {mem:.2f}GiB steps {state['steps_done']}",
                    force=True,
                )
                save_lora_checkpoint(ckpt, model, head, optimizer, scaler, state)
            if max_steps and call_steps >= max_steps:
                save_lora_checkpoint(ckpt, model, head, optimizer, scaler, state)
                status.set(stage, "paused", hash=digest, steps=state["steps_done"], epoch=epoch)
                print(f"{stage}: paused after {call_steps} steps this call", flush=True)
                return
        state["epoch"] = epoch + 1 if epoch < epochs else epoch
        state["next_batch"] = 0
        state["batch_order"] = None
        if len(holdout_encoded):
            probs = eval_probs(model, holdout_encoded, pad_id)
            atomic_write(
                fold_dir / f"epoch{epoch}.npy",
                lambda tmp, p=probs: np.save(tmp, p),
            )
        print(
            f"{stage}: epoch {epoch} done, mean loss {np.mean(losses):.4f}, "
            f"{time.time() - started:.0f}s elapsed",
            flush=True,
        )
        save_lora_checkpoint(ckpt, model, head, optimizer, scaler, state)
        if epoch == epochs:
            status.set(stage, "done", hash=digest, steps=state["steps_done"])
    print(f"{stage}: finished in {time.time() - started:.0f}s", flush=True)


def stage_cv(args):
    run = run_dir(args.run_id)
    if args.variant == "e5a":
        stage_cv_e5a(args)
        return
    variant = args.variant
    data = load_split("train")
    folds = load_folds(run)
    train_index = np.nonzero(folds != args.fold)[0]
    holdout = np.nonzero(folds == args.fold)[0]
    encoded_path = CACHE / "encoded-train.npz"
    if not encoded_path.exists():
        raise ValueError("Run extract first")
    encoded = load_encodings(encoded_path)
    labels = data.label.to_numpy()
    fold_dir = run / variant / f"fold{args.fold}"
    digest = hashlib.sha256(
        json.dumps(
            [sha256(encoded_path), sha256(run / "folds.tsv"), args.fold, args.epochs, variant, code_hash()],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    train_lora(
        args, variant,
        [encoded[i] for i in train_index], labels[train_index],
        [encoded[i] for i in holdout], fold_dir,
        f"cv-{variant}-fold{args.fold}", digest, args.epochs,
        args.max_steps_this_call, args.resume,
    )


# ---------------------------------------------------------------- select / refit / evaluate


def oof_probs(run, variant, epoch=None):
    folds = load_folds(run)
    probs = np.full((EXPECTED_ROWS["train"], len(LABELS)), np.nan, dtype=np.float32)
    for fold in sorted(set(folds.tolist())):
        base = run / variant / f"fold{fold}"
        path = base / (f"epoch{epoch}.npy" if epoch is not None else "epoch0.npy")
        holdout = np.nonzero(folds == fold)[0]
        try:
            block = np.load(path)
        except FileNotFoundError:
            raise ValueError(f"OOF block missing: {path}") from None
        if block.shape != (len(holdout), len(LABELS)):
            raise ValueError(f"Corrupt OOF block {path}")
        probs[holdout] = block
    if not np.isfinite(probs).all():
        raise ValueError("OOF table incomplete")
    if (probs < 0).any() or not np.allclose(probs.sum(1), 1):
        raise ValueError("Invalid OOF probabilities")
    return probs


def pick_best(f1_values):
    """Max F1-PN; ties prefer smaller epoch, then smaller LR."""
    best = None
    for key in sorted(f1_values):
        if best is None or f1_values[key] > f1_values[best] + 1e-12:
            best = key
    return best


def stage_select(args):
    run = run_dir(args.run_id)
    variant = args.variant
    y = load_split("train").label.to_numpy()
    scores = {}
    if variant == "e5a":
        found = {}
        for lr in E5A_LRS:
            lr_dir = run / "e5a" / "fold0" / f"lr{lr:g}"
            if not lr_dir.exists():
                raise ValueError(f"e5a select: {lr_dir} missing")
            for path in lr_dir.glob("epoch*.npy"):
                found.setdefault(int(path.stem[len("epoch"):]), set()).add(lr)
        for epoch, lrs in found.items():
            for lr in sorted(lrs):
                scores[(epoch, lr)] = f1_pn(y, collect_e5a(run, epoch, lr))
        key = pick_best(scores)
        probs = collect_e5a(run, *key)
        choice = {"epoch": key[0], "lr": key[1]}
    else:
        for epoch in range(1, args.epochs_max + 1):
            scores[epoch] = f1_pn(y, oof_probs(run, variant, epoch))
        key = pick_best(scores)
        probs = oof_probs(run, variant, key)
        choice = {"epoch": key}
    out_dir = run / "select" / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_path = out_dir / "oof.tsv"
    folds = load_folds(run)
    atomic_write(
        oof_path,
        lambda tmp: pd.DataFrame(
            {"row_id": np.arange(len(probs)), "fold": folds, **dict(zip(CLASSES, probs.T))}
        ).to_csv(tmp, sep="\t", index=False),
    )
    e5d_dir = out_dir / "e5d"
    fit_weights(y, probs, oof_path, e5d_dir, source=variant)
    weights = read_json(e5d_dir / "weights.json")
    selection = {
        "variant": variant,
        **choice,
        "folds_sha256": sha256(run / "folds.tsv"),
        "oof_sha256": sha256(oof_path),
        "oof_f1_pn": scores[key],
        "weights": {k: weights[k] for k in CLASSES},
        "code_sha256": code_hash(),
    }
    if variant != "e5a":
        selection["lora"] = read_json(run / variant / "fold0" / "config.json")
    write_json(run / "select" / variant / "selection.json", selection)
    status = Status(args.run_id)
    status.set(f"select-{variant}", "done", hash=sha256(oof_path))
    print(f"select {variant}: {choice} f1_pn={selection['oof_f1_pn']:.4f}", flush=True)


def collect_e5a(run, epoch, lr):
    probs = np.full((EXPECTED_ROWS["train"], len(LABELS)), np.nan, dtype=np.float32)
    folds = load_folds(run)
    for fold in sorted(set(folds.tolist())):
        path = run / "e5a" / f"fold{fold}" / f"lr{lr:g}" / f"epoch{epoch}.npy"
        holdout = np.nonzero(folds == fold)[0]
        try:
            block = np.load(path)
        except FileNotFoundError:
            raise ValueError(f"e5a block missing: {path}") from None
        if block.shape != (len(holdout), len(LABELS)):
            raise ValueError(f"Corrupt e5a cache {path}")
        probs[holdout] = block
    if not np.isfinite(probs).all():
        raise ValueError("e5a OOF incomplete")
    return probs


def f1_pn(y, probs):
    return metrics(y, probs.argmax(1) - 1)["f1_pn"]


def refit_lora(args, run, variant, epochs, y, stage, digest):
    """Keep training and prediction separately resumable, even after a VM restart."""
    train_stage = f"{stage}-train"
    train_dir = run / "refit" / variant / "train"
    if not Status(args.run_id).done(train_stage, digest):
        torch.manual_seed(SEED)
        train_lora(
            args, variant, load_encodings(CACHE / "encoded-train.npz"), y, [],
            train_dir, train_stage, digest, epochs, args.max_steps_this_call, args.resume,
        )
    status = Status(args.run_id)
    if not status.done(train_stage, digest):
        entry = status.get(train_stage)
        if entry.get("status") != "paused" or entry.get("hash") != digest:
            raise RuntimeError(f"Unexpected training state for {train_stage}")
        status.set(stage, "paused", hash=digest, steps=entry["steps"])
        return None

    decide = load_model()
    model = decide.model
    inject_lora(model, variant)
    state = load_lora_checkpoint(train_dir / "last.pt", model, head_of(model))
    if state["epoch"] != epochs or state["next_batch"] != 0:
        raise ValueError("Incomplete LoRA refit checkpoint")
    model.eval()
    encoded_val = load_encodings(CACHE / "encoded-validation.npz")
    return eval_probs(model, encoded_val, decide.tokenizer.pad_token_id)


def stage_refit(args):
    run = run_dir(args.run_id)
    variant = args.variant
    selection = read_json(run / "select" / variant / "selection.json")
    if selection["folds_sha256"] != sha256(run / "folds.tsv"):
        raise ValueError("Folds changed since selection")
    weights_path = run / "select" / variant / "e5d" / "weights.json"
    if read_json(weights_path)["train_sha256"] != sha256(run / "select" / variant / "oof.tsv"):
        raise ValueError("OOF file changed since weight fitting")
    weights = np.array([selection["weights"][k] for k in CLASSES])
    out_dir = run / "refit" / variant
    data = load_split("train")
    y = data.label.to_numpy()
    digest = hashlib.sha256(
        json.dumps([selection, code_hash()], sort_keys=True, default=str).encode()
    ).hexdigest()
    status = Status(args.run_id)
    stage = f"refit-{variant}"
    if status.done(stage, digest):
        print(f"{stage}: already done", flush=True)
        return
    status.start(stage, digest)
    if variant == "e5a":
        features, _ = load_features("train")
        head = fit_head(features, y, selection["lr"], selection["epoch"])
        val_features, _ = load_features("validation")
        probs = head_probs(head, val_features)
        atomic_write(
            out_dir / "head.safetensors",
            lambda tmp: torch.save(
                {"weight": head.weight.detach().cpu(), "bias": head.bias.detach().cpu()}, tmp
            ),
        )
    else:
        probs = refit_lora(args, run, variant, selection["epoch"], y, stage, digest)
        if probs is None:
            return
        # Training updated status.json from its own Status instance.
        status = Status(args.run_id)
    val_data = load_split("validation")
    result = val_data[["entity", "label"]].copy()
    result[list(CLASSES)] = probs
    result["prediction_before"] = probs.argmax(1) - 1
    result["prediction"] = (probs * weights).argmax(1) - 1
    atomic_write(
        out_dir / "validation.tsv",
        lambda tmp: result.to_csv(tmp, sep="\t", index_label="row_id"),
    )
    config = {
        "variant": variant,
        "model": MODEL,
        "revision": REVISION,
        "selection": selection,
        "weights": {k: float(w) for k, w in zip(CLASSES, weights, strict=True)},
    }
    write_json(out_dir / "config.json", config)
    status.set(stage, "done", hash=digest)
    print(f"refit {variant}: done", flush=True)


def stage_evaluate(args):
    run = run_dir(args.run_id)
    variant = args.variant
    out_dir = run / variant
    result = pd.read_csv(run / "refit" / variant / "validation.tsv", sep="\t", keep_default_na=False)
    selection = read_json(run / "select" / variant / "selection.json")
    val = load_split("validation")
    train = load_split("train")
    if not np.array_equal(result.row_id.to_numpy(), val.index) or not result[
        ["entity", "label"]
    ].equals(val[["entity", "label"]]):
        raise ValueError("validation.tsv does not match validation rows")
    probs = result[CLASSES].to_numpy(dtype=float)
    if (probs < 0).any() or not np.allclose(probs.sum(1), 1) or not np.isfinite(probs).all():
        raise ValueError("Invalid validation probabilities")
    before = result.prediction_before.to_numpy()
    if not np.array_equal(before, probs.argmax(1) - 1):
        raise ValueError("prediction_before must be the unweighted argmax")
    weights = np.array([selection["weights"][k] for k in CLASSES])
    after = (probs * weights).argmax(1) - 1
    if not np.array_equal(after, result.prediction.to_numpy()):
        raise ValueError("prediction column disagrees with weights")
    y = val.label.to_numpy()
    unseen = ~val.sentence.isin(train.sentence).to_numpy()
    baseline = pd.read_csv(E3B_DIR / "validation.tsv", sep="\t", keep_default_na=False)
    base_pred = baseline.prediction.to_numpy()
    if not np.array_equal(baseline.row_id.to_numpy(), val.index):
        raise ValueError("E3b dynamic baseline rows differ")
    sentences = val.sentence.to_numpy()
    unique = np.unique(sentences)
    groups = [np.nonzero(sentences == s)[0] for s in unique]
    rng = np.random.default_rng(SEED)
    diffs = np.empty(10_000)
    for i in range(len(diffs)):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[j] for j in pick])
        diffs[i] = metrics(y[idx], after[idx])["f1_pn"] - metrics(y[idx], base_pred[idx])["f1_pn"]
    low, high = np.percentile(diffs, [2.5, 97.5])
    report = {
        "variant": variant,
        "model": MODEL,
        "revision": REVISION,
        "rows": len(val),
        "labels": [-1, 0, 1],
        "selection": {k: selection[k] for k in ("epoch", "lr") if k in selection},
        "weights": selection["weights"],
        "before": metrics(y, before),
        **metrics(y, after),
        "unseen_sentences": {
            "rows": int(unseen.sum()),
            "before": metrics(y[unseen], before[unseen]),
            "after": metrics(y[unseen], after[unseen]),
        },
        "paired_bootstrap_vs_e3b_dynamic": {
            "resamples": len(diffs),
            "seed": SEED,
            "units": len(unique),
            "mean": float(diffs.mean()),
            "ci95": [float(low), float(high)],
            "includes_zero": bool(low <= 0 <= high),
        },
        "reference_f1_pn": REFERENCE,
    }
    write_json(out_dir / "metrics.json", report)
    status = Status(args.run_id)
    status.set(f"evaluate-{variant}", "done", hash=sha256(out_dir / "metrics.json"))
    print(json.dumps(report, indent=2), flush=True)


def stage_report(args):
    run = run_dir(args.run_id)
    status = Status(args.run_id)
    lines = [f"run {args.run_id}", f"status file: {status.path}"]
    for stage, entry in sorted(status.data.items()):
        lines.append(f"  {stage}: {entry.get('status')} {entry.get('hash', '')[:12]}")
    for variant in VARIANTS:
        path = run / variant / "metrics.json"
        if path.exists():
            report = read_json(path)
            lines.append(
                f"  {variant}: F1-PN {report['f1_pn'] * 100:.2f} "
                f"Macro {report['f1_macro'] * 100:.2f} "
                f"(before {report['before']['f1_pn'] * 100:.2f})"
            )
        else:
            lines.append(f"  {variant}: no metrics")
    print("\n".join(lines), flush=True)


def stage_smoke(args):
    run = run_dir(args.run_id)
    smoke_dir = run / f"smoke-{args.variant}-{int(time.time())}"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    data = load_split("train").head(args.limit)
    decide = load_model()
    model = decide.model
    encoded = encode_all(decide, data, Logger())
    head = head_of(model)
    # untrained head must reproduce the pipeline and score_batch
    item = request(data.iloc[0], QUESTION_E1B)
    reference = torch.tensor(
        [decide(item)["sentiment"]["probabilities"][name] for name in LABELS]
    )
    sequences = [s for row in encoded[:2] for s in row]
    batched = score_batch(model, sequences, decide.tokenizer.pad_token_id, prefix_cache=False)
    feats = extract_features(model, sequences, decide.tokenizer.pad_token_id, prefix_cache=False)
    feats = torch.tensor(feats.detach().cpu()).to(model.device)  # leave inference mode for autograd use
    mine = probs_from_features(model, feats)
    torch.testing.assert_close(batched[0], reference, **TOL)
    torch.testing.assert_close(mine[0], reference, **TOL)
    print(f"smoke {args.variant}: pipeline agreement max |Δp|={(mine[0] - reference).abs().max():.4f}", flush=True)
    if args.variant == "e5a":
        y = data.label.to_numpy()
        x = torch.from_numpy(feats.detach().cpu().numpy().reshape(-1, HEAD_UNITS)).to(head.weight.device)
        target = torch.from_numpy(y[:2] + 1).to(head.weight.device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
        first = None
        for step in range(6):
            optimizer.zero_grad()
            logits = head(x).reshape(-1, len(LABELS))
            loss = torch.nn.functional.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
            if first is None:
                first = loss.item()
        print(f"smoke e5a: loss {first:.4f} -> {loss.item():.4f}", flush=True)
        assert loss.item() < first, "head loss must decrease"
    else:
        base = score_batch(model, sequences, decide.tokenizer.pad_token_id, prefix_cache=False)
        inject_lora(model, args.variant)
        after = score_batch(model, sequences, decide.tokenizer.pad_token_id, prefix_cache=False)
        torch.testing.assert_close(after, base, **TOL)  # zero B reproduces the base
        trainable = trainable_parameters(model)
        _frozen_name, frozen_param = next(iter(model.backbone.named_parameters()))
        frozen_ref = frozen_param.detach().clone()
        head_ref = head.weight.detach().clone()
        optimizer = torch.optim.AdamW(trainable, lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", init_scale=128.0, growth_interval=10_000_000) if torch.cuda.is_available() else None
        y = data.label.to_numpy()
        # real training path: features computed inside the injected model
        seqs = [s for row in encoded[:2] for s in row]
        first = None
        for step in range(8):
            loss = lora_step(model, head, scaler, seqs, y[:2], decide.tokenizer.pad_token_id)
            for name, p in model.named_parameters():
                if p.requires_grad and name.endswith(".B.weight"):
                    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
            finish_step(optimizer, scaler, trainable, Logger())
            if first is None:
                first = loss
        assert loss < first, "LoRA loss must decrease"
        assert torch.equal(frozen_param.detach(), frozen_ref), "backbone must stay frozen"
        assert not torch.equal(head.weight.detach(), head_ref), "head must change"
        print(f"smoke {args.variant}: loss {first:.4f} -> {loss:.4f}, grads finite", flush=True)
    print(f"smoke {args.variant}: ok, artifacts in {smoke_dir} (stage status untouched)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--seed", type=int, default=SEED)
    p = sub.add_parser("smoke")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--limit", type=int, default=24)
    p = sub.add_parser("extract")
    p.add_argument("--split", required=True, choices=SPLITS)
    p = sub.add_parser("cv")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--max-steps-this-call", type=int)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("select")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--epochs-max", type=int, default=10)
    p = sub.add_parser("refit")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--max-steps-this-call", type=int)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("evaluate")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    sub.add_parser("report")
    args = parser.parse_args()
    if args.run_id and any(c in args.run_id for c in "/\\"):
        parser.error("--run-id must not contain path separators")
    RUNS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    globals()[f"stage_{args.command}"](args)


if __name__ == "__main__":
    main()
