"""Resumable fold-wise OOF training for Giga HAMAM.

Each fold trains on a 4/5 subset of train_data.csv (StratifiedGroupKFold over
normalized sentences, same protocol as e10_check) and dumps held-out logits
for every evaluation point (epoch halves). Outputs land in
checkpoints/oof/fold<k>/: eval_e{epoch}h{half}.tsv, evals.jsonl, best.pt,
fold.json. A fold with fold.json present is skipped on restart, so the run
can span several Colab sessions. The colleague's giga/train.py stays
untouched; this script reuses its evaluate/scores helpers.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
os.environ["UNSLOTH_LORA_BASE_INT8"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "rusentne"
sys.path.insert(0, str(HERE))

FIELDS = ["fold_row_id", "sentence", "entity", "entity_tag",
          "entity_pos_start_rel", "entity_pos_end_rel", "label"]


def write_fold_file(rows, ids, path):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(FIELDS)
        for i in ids:
            row = rows[i]
            writer.writerow([i, row["sentence"], row["entity"], row["entity_tag"],
                             row["entity_pos_start_rel"], row["entity_pos_end_rel"], row["label"]])


def dump_logits(path, split, logits):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["fold_row_id", "label", "logit_neg", "logit_neu", "logit_pos"])
        for i, row in enumerate(split.rows):
            writer.writerow([i, row["label"], *logits[i].tolist()])


def evaluate(model, split, dtype):
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype):
        logits = torch.empty((len(split.rows), 3), device="cuda")
        for indices in gtrain.evaluation_batches(split):
            idx, inputs = split.batch(indices)
            logits[idx] = model(*inputs)
    if not logits.isfinite().all():
        raise ValueError("Nonfinite evaluation logits")
    return logits.cpu()


def run_fold(k, rows, tr_ids, va_ids, tok, root, dtype):
    oof = root / f"fold{k}"
    if (oof / "fold.json").exists():
        print(f"fold {k}: complete, skipping", flush=True)
        return
    oof.mkdir(parents=True, exist_ok=True)
    (oof / "evals.jsonl").write_text("")
    (DATA / "oof").mkdir(exist_ok=True)
    write_fold_file(rows, tr_ids, DATA / "oof" / f"fold{k}_train.csv")
    write_fold_file(rows, va_ids, DATA / "oof" / f"fold{k}_dev.csv")
    train_split = Split(f"oof/fold{k}_train.csv", tok)
    dev_split = Split(f"oof/fold{k}_dev.csv", tok)
    torch.manual_seed(42)
    random.seed(42)
    model = Hamam(tok, args.backend, args.rank)
    lora = [p for p in model.encoder.parameters() if p.requires_grad]
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    opt = torch.optim.AdamW([dict(params=lora, lr=5e-5), dict(params=head, lr=1e-4)],
                            weight_decay=0.01, fused=True)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1., 0.1, 1.], device="cuda"),
                                          reduction="sum")
    epochs = 1 if args.smoke else args.epochs
    batches = math.ceil(len(train_split.rows) / args.batch_size)
    total = epochs * batches
    schedule = get_linear_schedule_with_warmup(opt, 1 if args.smoke else total // 10, total)
    best, step = -1.0, 0
    gtrain.verify_attention(model, train_split)
    started = time.monotonic()
    evals = []
    for epoch in range(epochs):
        order = train_split.batches(args.batch_size, shuffle=True)
        if args.smoke:
            order = order[:4]
            batches = min(batches, 4)
        model.train()
        for batch_no, indices in enumerate(order, 1):
            opt.zero_grad(set_to_none=True)
            length = max(train_split.lengths[i] for i in indices)
            micro = gtrain.microbatch_size(length, args.batch_size)
            batch_idx = torch.tensor(indices, device="cuda")
            denominator = criterion.weight[train_split.y[batch_idx]].sum()
            loss = torch.zeros((), device="cuda")
            for start in range(0, len(indices), micro):
                idx = batch_idx[start:start + micro]
                inputs = train_split.inputs(idx, length)
                with torch.autocast("cuda", dtype):
                    logits = model(*inputs)
                    part = criterion(logits, train_split.y[idx]) / denominator
                part.backward()
                loss += part.detach()
            torch.nn.utils.clip_grad_norm_(lora + head, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            step += 1
            if batch_no in (batches // 2, batches):
                values = evaluate(model, dev_split, dtype)
                metrics = gtrain.scores(dev_split.y, values)
                half = batch_no // (batches // 2)
                name = f"eval_e{epoch + 1}h{half}.tsv"
                dump_logits(oof / name, dev_split, values)
                evals.append(dict(epoch=epoch + 1, half=half, step=step,
                                  f1_pn=metrics["f1_pn"], macro=metrics["macro"],
                                  accuracy=metrics["accuracy"], loss=loss.item()))
                with (oof / "evals.jsonl").open("a") as f:
                    print(json.dumps(evals[-1]), file=f)
                print(f"fold {k} epoch {epoch + 1} half {half} | F1-PN {metrics['f1_pn']:.2f} | "
                      f"Macro {metrics['macro']:.2f} | best {max(best, metrics['f1_pn']):.2f} | "
                      f"{time.monotonic() - started:.0f}s", flush=True)
                if metrics["f1_pn"] > best:
                    best = metrics["f1_pn"]
                    gtrain.save_weights(model, oof / "best.pt")
                model.train()
    summary = dict(fold=k, train_rows=len(tr_ids), dev_rows=len(va_ids),
                   rank=args.rank, backend=args.backend, dtype=str(dtype),
                   epochs=epochs, batch_size=args.batch_size, seed=args.seed,
                   best_f1_pn=best, evals=evals, elapsed_s=time.monotonic() - started)
    (oof / "fold.json").write_text(json.dumps(summary, indent=2))
    del model, train_split, dev_split
    gc.collect()
    torch.cuda.empty_cache()
    print(f"fold {k} done, best F1-PN {best:.2f}, {summary['elapsed_s'] / 3600:.2f} h", flush=True)


def main():
    rows = list(csv.DictReader((DATA / "train_data.csv").open(encoding="utf-8-sig", newline=""),
                               delimiter="\t"))
    y = [int(r["label"]) for r in rows]
    groups = [" ".join(r["sentence"].casefold().split()) for r in rows]
    sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    splits = list(sgkf.split(np.zeros(len(rows)), y, groups))
    wanted = range(args.folds) if args.only is None else {int(x) for x in args.only.split(",")}
    for k in wanted:
        run_fold(k, rows, splits[k][0], splits[k][1], tok, root, dtype)


if __name__ == "__main__":
    os.chdir(HERE)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["unsloth", "peft"], default="unsloth")
    parser.add_argument("--rank", type=int, choices=[32, 64], default=32)
    parser.add_argument("--batch-size", type=int, choices=[8, 16], default=8)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--only", help="Comma-separated fold ids, e.g. 0,2")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.backend == "unsloth":
        import unsloth  # Must precede transformers and peft.
    import gc

    import numpy as np
    import torch
    from sklearn.model_selection import StratifiedGroupKFold
    from transformers import get_linear_schedule_with_warmup
    from hamam import Hamam, Split, tokenizer
    import train as gtrain

    gtrain.torch = torch
    dtype = {"auto": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
             "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    root = (HERE / "checkpoints" / ("oof_smoke" if args.smoke else "oof")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    print("backend", args.backend, "rank", args.rank, "dtype", dtype,
          "bf16 supported", torch.cuda.is_bf16_supported(), flush=True)
    main()