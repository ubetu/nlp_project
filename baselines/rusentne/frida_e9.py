"""E9d/E9e: train TextCNN and E8 fusion on cached inputs, in Colab."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import frida_e5 as e5
import frida_e8 as e8
import frida_e9_cache as cache
from frida_e2_search import CLASSES, metrics
from frida_e8_eval import evaluate

VARIANTS = ("e9d", "e9e")
KERNELS = (2, 3, 5)
CHANNELS = 128
REFERENCE = e5.ROOT / "runs/e8/heads-v1"


class Hybrid(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.frida = nn.Sequential(
            nn.Linear(5 * e5.HEAD_UNITS, e8.WIDTH), nn.LayerNorm(e8.WIDTH),
            nn.GELU(), nn.Dropout(e8.DROPOUT),
        )
        self.project = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, CHANNELS))
        self.convs = nn.ModuleList(nn.Conv1d(CHANNELS, CHANNELS, k) for k in KERNELS)
        width = e8.WIDTH + len(KERNELS) * CHANNELS
        self.fusion = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, e8.WIDTH), nn.GELU(),
            nn.Dropout(e8.DROPOUT), nn.Linear(e8.WIDTH, 3),
        )
        self.position = None
        if variant == "e9e":
            self.position = nn.Embedding(2 * cache.RADIUS + 1, CHANNELS)
            nn.init.normal_(self.position.weight, std=0.1)

    def forward(self, joint, tokens, lengths, distances):
        h = self.project(tokens)
        if self.position is not None:
            h = h + self.position(distances + cache.RADIUS)
        h = h.transpose(1, 2)
        features = [self.frida(joint)]
        for kernel, conv in zip(KERNELS, self.convs):
            maps = F.gelu(conv(h))
            # Only windows entirely inside the original sentence can win max pooling.
            valid = torch.arange(maps.size(2), device=h.device) + kernel <= lengths[:, None]
            features.append(maps.masked_fill(~valid[:, None], -torch.inf).amax(2))
        return self.fusion(torch.cat(features, dim=1))


class Tokens:
    def __init__(self, arrays, device):
        index = arrays["index"]
        ptr = arrays["starts"]
        self.lengths = np.diff(ptr)[index]
        self.start = torch.tensor(ptr[index], device=device)
        self.n = torch.tensor(self.lengths, device=device)
        self.vectors = torch.tensor(arrays["vectors"], device=device)
        self.dist = torch.tensor(arrays["distances"], dtype=torch.long, device=device)
        self.steps = torch.arange(self.dist.size(1), device=device)
        if self.lengths.min() < max(KERNELS) or ptr[-1] != len(self.vectors):
            raise ValueError("Invalid cache offsets")

    def get(self, idx, width):
        n = self.n[idx]
        offsets = torch.minimum(self.steps[:width], n[:, None] - 1)
        return (self.vectors[self.start[idx, None] + offsets].float(), n, self.dist[idx, :width])


def batches(rows, tokens, epoch=None):
    # Length buckets reduce padding. Restore row order when scoring.
    order = rows[np.argsort(tokens.lengths[rows], kind="stable")]
    blocks = [order[i:i + 4 * e8.BATCH].copy() for i in range(0, len(order), 4 * e8.BATCH)]
    if epoch is not None:
        rng = np.random.default_rng(e8.SEED + epoch)
        for block in blocks:
            rng.shuffle(block)
    parts = [b[i:i + e8.BATCH] for b in blocks for i in range(0, len(b), e8.BATCH)]
    if epoch is not None:
        rng.shuffle(parts)
    for ids in parts:
        width = int(tokens.lengths[ids].max())
        yield torch.as_tensor(ids, device=tokens.n.device), width


@torch.inference_mode()
def predict(model, z, tokens, rows, shift=0):
    model.eval()
    out = torch.empty((len(z), 3), device=z.device)
    for idx, width in batches(rows, tokens):
        logits = model(z[idx - shift], *tokens.get(idx, width))
        out[idx - shift] = logits.softmax(-1)
    p = out[rows - shift].cpu().numpy()
    e8.check_probs(p)
    return p


def train(variant, lr, epochs, x, labels, tokens, fit, test=None):
    torch.manual_seed(e8.SEED)
    mean, scale = e8.normalize(x[fit])
    z = e8.joint((x - mean) / scale)
    model = Hybrid(variant).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=e8.DECAY)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for idx, width in batches(fit, tokens, epoch):
            optimizer.zero_grad(set_to_none=True)
            logits = model(z[idx], *tokens.get(idx, width))
            loss = F.cross_entropy(logits, labels[idx])
            loss.backward()
            optimizer.step()
        if test is not None:
            history.append(predict(model, z, tokens, test))
    return model, mean, scale, history


def search(out, name, folds, frame, x, labels, tokens, source):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    y = frame.label.to_numpy()
    trials, best = [], None
    for lr in e8.RATES:
        probs = np.full((e8.EPOCHS, len(y), 3), np.nan, np.float32)
        for fold in range(3):
            fit, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            _, _, _, history = train(name, lr, e8.EPOCHS, x, labels, tokens, fit, test)
            probs[:, test] = np.stack(history)
            print(name, lr, fold, round(time.monotonic() - start, 1), flush=True)
        for epoch, p in enumerate(probs, 1):
            e8.check_probs(p)
            raw = metrics(y, p.argmax(1) - 1)
            trials.append({"lr": lr, "epoch": epoch, "f1_pn": raw["f1_pn"],
                           "f1_macro": raw["f1_macro"]})
            key = (raw["f1_pn"], -epoch, -lr)
            if best is None or key > best[0]:
                best = (key, p.copy())
    (_, neg_epoch, neg_lr), p = best
    inner = np.full(len(frame), -1)
    for k in range(3):
        inner[folds == k] = e5._split_folds(frame[folds == k], 3, e8.SEED)
    pd.DataFrame(trials).to_csv(out / "search.tsv", sep="\t", index=False)
    pd.DataFrame({"row_id": frame.index, "fold": folds, **dict(zip(CLASSES, p.T))}).to_csv(
        out / "oof.tsv", sep="\t", index=False)
    w = e8.calibrate(y, p.astype(float), 401)
    choice = {
        "variant": name, "lr": -neg_lr, "epoch": -neg_epoch,
        **e8.score(y, p, folds, inner), "weights": dict(zip(CLASSES, w)),
        "fit_on_oof": metrics(y, (p * w).argmax(1) - 1),
        "oof_sha256": e5.sha256(out / "oof.tsv"), "source": source,
        "seed": e8.SEED, "batch": e8.BATCH, "width": e8.WIDTH, "kernels": KERNELS,
        "channels": CHANNELS, "dropout": e8.DROPOUT, "decay": e8.DECAY,
        "seconds": time.monotonic() - start,
    }
    e5.write_json(out / "selection.json", choice)
    print("Selected", name, -neg_epoch, -neg_lr, choice["crossfit"]["f1_pn"], w, flush=True)


def refit(out, name, frame, x, labels, tokens, source, reference):
    cfg = e5.read_json(out / "selection.json")
    if (cfg["variant"] != name or cfg["source"] != source
            or cfg["oof_sha256"] != e5.sha256(out / "oof.tsv")):
        raise ValueError("Selection inputs changed")
    model, mean, scale, _ = train(
        name, cfg["lr"], cfg["epoch"], x, labels, tokens, np.arange(len(frame))
    )
    state = {"model": model.cpu().state_dict(), "mean": mean.cpu(), "scale": scale.cpu()}
    e5.atomic_write(out / "head.pt", lambda tmp: torch.save(state, tmp))
    saved = torch.load(out / "head.pt", map_location=x.device, weights_only=True)
    restored = Hybrid(name).to(x.device)
    restored.load_state_dict(saved["model"])
    val, _ = e8.cached("validation", x.device)
    z = e8.joint((val - saved["mean"]) / saved["scale"])
    rows = len(frame) + np.arange(len(val))
    p = predict(restored, z, tokens, rows, shift=len(frame))
    data = e5.load_split("validation")
    result = data[["entity", "label"]].copy()
    result.insert(0, "row_id", data.index)
    result[CLASSES] = p
    result["prediction_before"] = p.argmax(1) - 1
    result["prediction"] = (p * [cfg["weights"][k] for k in CLASSES]).argmax(1) - 1
    baseline = pd.read_csv(reference / "validation.tsv", sep="\t", keep_default_na=False)
    report = evaluate(data, frame, baseline, result)
    report.update(variant=name, reference="E8 norm weighted",
                  reference_sha256=e5.sha256(reference / "validation.tsv"))
    result.to_csv(out / "validation.tsv", sep="\t", index=False)
    e5.write_json(out / "metrics.json", report)
    print(name, report["before"], report["after"], report["paired"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "refit"))
    parser.add_argument("--out", type=Path, default=e5.ROOT / "runs/e9/cnn-v1")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--cache", type=Path, default=cache.CACHE)
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    arrays, manifest = cache.load_cache(args.cache)
    if manifest["rows"] != [e5.EXPECTED_ROWS[s] for s in ("train", "validation")]:
        raise ValueError("Cache split mismatch")
    tokens = Tokens(arrays, "cuda")
    frame = e5.load_split("train")
    x, info = e8.cached("train", "cuda")
    labels = torch.tensor(frame.label.to_numpy() + 1, device=x.device)
    ref = e5.read_json(args.reference / "selection.json")
    oof = args.reference / "oof.tsv"
    folds = pd.read_csv(oof, sep="\t")
    if (ref["oof_sha256"] != e5.sha256(oof) or not np.array_equal(folds.row_id, frame.index)
            or not np.array_equal(e5.build_folds(frame, 3, e8.SEED), folds.fold)):
        raise ValueError("E8 reference or fold mismatch")
    source = {
        "tokens": manifest["sha256"], "frida": info["digest"], "reference": ref["oof_sha256"],
        "code": e5.sha256(__file__), "e8": e5.sha256(e8.__file__),
    }
    for name in ([args.variant] if args.variant else VARIANTS):
        out = args.out / name
        if args.stage == "search":
            search(out, name, folds.fold.to_numpy(), frame, x, labels, tokens, source)
        else:
            refit(out, name, frame, x, labels, tokens, source, args.reference)


if __name__ == "__main__":
    main()
