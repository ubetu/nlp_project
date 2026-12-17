"""Train one HAMAM model, or check the full path with --smoke."""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from tqdm import tqdm

os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
os.environ["UNSLOTH_LORA_BASE_INT8"] = "0"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def evaluation_batches(split):
    # Bound the padded length of both HAMAM views, including the long tail.
    for indices in split.batches(64):
        length = max(split.lengths[i] for i in indices)
        size = 64 if length <= 64 else 32 if length <= 128 else 16
        for start in range(0, len(indices), size):
            yield indices[start:start+size]


def evaluate(model, split):
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        logits = torch.empty((len(split.rows), 3), device="cuda")
        for indices in evaluation_batches(split):
            idx, inputs = split.batch(indices)
            logits[idx] = model(*inputs)
    if not logits.isfinite().all():
        raise ValueError("Nonfinite evaluation logits")
    return logits.cpu()


def scores(gold, logits):
    gold = gold.cpu()
    pred = logits.argmax(-1)
    matrix = torch.bincount(gold * 3 + pred, minlength=9).reshape(3, 3)
    f1 = 200 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    confidence = logits.softmax(-1).amax(1)
    correct = pred == gold
    ce = torch.nn.functional.cross_entropy(logits, gold, reduction="none")
    weights = torch.where(gold == 1, 0.1, 1.0)
    return dict(f1_pn=f1[[0, 2]].mean().item(), macro=f1.mean().item(),
                ce=ce.mean().item(), weighted_ce=((ce * weights).sum() / weights.sum()).item(),
                confidence=confidence.mean().item(), accuracy=correct.float().mean().item(),
                errors_over_99=int(((~correct) & (confidence > 0.99)).sum()),
                per_class=f1.tolist(), confusion=matrix.tolist())


def save_table(path, split, logits):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["row_id", "entity", "label", "prediction", "logit_neg", "logit_neu", "logit_pos"])
        for i, (row, values) in enumerate(zip(split.rows, logits, strict=True)):
            writer.writerow([i, row["entity"], row.get("label", ""), int(values.argmax()) - 1, *values.tolist()])


def save_weights(model, path):
    temp = path.with_suffix(".tmp")
    torch.save({k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}, temp)
    temp.replace(path)


def restore(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if set(state) != {k for k, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Incompatible adapter and classifier weights")
    model.load_state_dict(state, strict=False)


def verify_attention(model, split):
    model.eval()
    with torch.no_grad():
        _, (ids, attention, _) = split.batch([0])
        ids = ids.repeat(2, 1)
        ids[1, split.lengths[0] - 2] = ids[0, 0]
        h = model.encoder(input_ids=ids, attention_mask=attention.repeat(2, 1)).last_hidden_state
        change = (h[0, 1] - h[1, 1]).float().norm().item()
        print("right-context delta", change)
        if not 0 < change < math.inf:
            raise RuntimeError("Right context not visible")


def microbatch_size(length, batch_size):
    # 16 x 40 and 16 x 48 already caused CUDA allocator retries on the 16 GiB card.
    limit = 16 if length <= 32 else 8 if length <= 64 else 4 if length <= 120 else 2
    return min(batch_size, limit)


def train(model, train_set, dev, root, smoke):
    lora = [p for p in model.encoder.parameters() if p.requires_grad]
    head = [p for k, p in model.named_parameters() if not k.startswith("encoder.")]
    opt = torch.optim.AdamW([dict(params=lora, lr=5e-5), dict(params=head, lr=1e-4)],
                            weight_decay=0.01, fused=True)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1., 0.1, 1.], device="cuda"),
                                          reduction="sum")
    batches = math.ceil(len(train_set.rows) / args.batch_size)
    total = 6 * batches
    schedule = get_linear_schedule_with_warmup(opt, 1 if smoke else total // 10, total)
    seen = {r["sentence"] for r in train_set.rows}
    fresh = torch.tensor([r["sentence"] not in seen for r in dev.rows])
    best, step = -1, 0
    weights = root / "best.pt"
    verify_attention(model, train_set)
    started = time.monotonic()
    for epoch in range(6):
        # Cumulative sums over examples, reset once per epoch. Avoid per-batch CPU sync.
        stats = torch.zeros(5, device="cuda", dtype=torch.float64)
        examples = 0
        order = train_set.batches(args.batch_size, shuffle=True)
        if smoke:
            # Include an entire batch of the longest inputs, even with an uneven last batch.
            longest = sorted(range(len(train_set.rows)), key=train_set.lengths.__getitem__)[-args.batch_size:]
            short = next(x for x in order if max(train_set.lengths[i] for i in x) == 32)
            order = [short] + order[:2] + [longest]
        model.train()
        progress = tqdm(order, desc=f"Epoch {epoch+1}/6", unit="step", dynamic_ncols=True,
                        file=sys.stdout, disable=smoke)
        for batch_no, indices in enumerate(progress, 1):
            opt.zero_grad(set_to_none=True)
            # Both the original and masked sequences go through the encoder.
            # Normalize once per logical batch to preserve weighted CE across microbatches.
            length = max(train_set.lengths[i] for i in indices)
            micro = microbatch_size(length, args.batch_size)
            batch_idx = torch.tensor(indices, device="cuda")
            denominator = criterion.weight[train_set.y[batch_idx]].sum()
            loss = torch.zeros((), device="cuda")
            for start in range(0, len(indices), micro):
                idx = batch_idx[start:start+micro]
                inputs = train_set.inputs(idx, length)
                with torch.autocast("cuda", torch.bfloat16):
                    logits = model(*inputs)
                    part = criterion(logits, train_set.y[idx]) / denominator
                part.backward()
                loss += part.detach()
                with torch.no_grad():
                    gold = train_set.y[idx]
                    prob, pred = logits.detach().float().softmax(-1).max(1)
                    ce = torch.nn.functional.cross_entropy(logits.detach().float(), gold, reduction="sum")
                    stats[:3] += torch.stack((ce, prob.sum(), (pred == gold).sum()))
            stats[3] += loss * denominator
            stats[4] += denominator
            examples += len(indices)
            if smoke and batch_no == 2:
                for name, params in [("lora", lora), ("mask", [model.mask]), ("head", list(model.out.parameters()))]:
                    if any(p.grad is None for p in params) or not any(p.grad.abs().max() > 0 for p in params):
                        raise RuntimeError(f"Missing gradients for {name}")
            torch.nn.utils.clip_grad_norm_(lora + head, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            step += 1
            if not smoke and (batch_no == 1 or step % 5 == 0):
                progress.set_postfix(ce=f"{stats[0].item()/examples:.4g}",
                                     wce=f"{(stats[3]/stats[4]).item():.4g}",
                                     lr=f"{opt.param_groups[0]['lr']:.2e}",
                                     peak_GiB=f"{torch.cuda.max_memory_allocated()/2**30:.2f}")
            if smoke:
                print("step", step, "loss", round(loss.item(), 4), "seconds", round(time.monotonic()-started, 1),
                      "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
            if smoke:
                if batch_no == len(order):
                    model.eval()
                    with torch.no_grad():
                        expected = model(*inputs)
                        save_weights(model, weights)
                        model.out.bias.add_(1.)
                        restore(model, weights)
                        torch.testing.assert_close(model(*inputs), expected)
                    print("Smoke passed, including save and reload.")
                    return
                continue
            if batch_no in (batches // 2, batches):
                progress.set_description("Validation")
                opt.zero_grad(set_to_none=True)
                val_start = time.monotonic()
                values = evaluate(model, dev)
                val_seconds = time.monotonic() - val_start
                progress.set_description(f"Epoch {epoch+1}/6")
                metrics = scores(dev.y, values)
                unseen = scores(dev.y.cpu()[fresh], values[fresh])
                ce_sum, conf_sum, correct, weighted_sum, weight = stats.tolist()
                training = dict(ce=ce_sum/examples, weighted_ce=weighted_sum/weight,
                                confidence=conf_sum/examples, accuracy=correct/examples, examples=examples)
                metrics.update(step=step, epoch=epoch + batch_no/batches,
                               rank=args.rank, batch_size=args.batch_size, val_seconds=val_seconds,
                               train=training, unseen=unseen["f1_pn"], unseen_metrics=unseen,
                               lr=opt.param_groups[0]["lr"], elapsed_s=time.monotonic()-started)
                tqdm.write(f"Step {step}/{total} | F1-PN {metrics['f1_pn']:.2f} | "
                           f"Macro-F1 {metrics['macro']:.2f} | Unseen {metrics['unseen']:.2f} | "
                           f"Best {max(best, metrics['f1_pn']):.2f} | dev {val_seconds:.1f}s")
                tqdm.write(f"CE train/dev {training['ce']:.4g}/{metrics['ce']:.4g} | "
                           f"dev confidence {metrics['confidence']:.2%} | accuracy {metrics['accuracy']:.2%} | "
                           f"errors >99% {metrics['errors_over_99']}")
                with (root / "history.jsonl").open("a") as f:
                    print(json.dumps(metrics), file=f)
                if metrics["f1_pn"] > best:
                    best = metrics["f1_pn"]
                    save_weights(model, weights)
                    save_table(root / "validation.tsv", dev, values)
                    (root / "metrics.json").write_text(json.dumps(metrics, indent=2))
                model.train()


def main():
    torch.manual_seed(42)
    random.seed(42)
    tok = tokenizer()
    name = args.backend if args.rank == 32 else f"{args.backend}_r{args.rank}"
    if args.batch_size != 8:
        name += f"_b{args.batch_size}"
    root = HERE / ("smoke" if args.smoke else "checkpoints") / name
    root.mkdir(parents=True, exist_ok=True)
    if not args.smoke and not args.final and (root / "history.jsonl").exists():
        raise FileExistsError(f"Existing training run in {root}")
    model = Hamam(tok, args.backend, args.rank)
    if args.final:
        restore(model, root / "best.pt")
        model.eval()
        dev = Split("validation_data_labeled.csv", tok)
        with (root / "validation.tsv").open(encoding="utf8") as f:
            reference = [int(r["prediction"]) for r in csv.DictReader(f, delimiter="\t")]
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            indices = list(range(16))
            _, inputs = dev.batch(indices)
            views = model(*inputs, return_views=True)
            delta = (views[:, 0] - views[:, 1]).abs().mean()
            if not 0 < delta.item() < math.inf:
                raise RuntimeError("Invalid HAMAM views")
            pred = views.mean((0, 1)).argmax(1).cpu() - 1
            print("Original/masked logit MAE", delta.item(), "dev matches",
                  sum(p == reference[i] for i, p in enumerate(pred.tolist())), "of 16")
        test = Split("final_data.csv", tok)
        logits = evaluate(model, test)
        save_table(root / "final.tsv", test, logits)
        labels = (logits.argmax(1) - 1).tolist()
        if len(labels) != 1947:
            raise ValueError("Unexpected test length")
        data = "".join(f"{v}\r\n" for v in labels).encode("ascii")
        with ZipFile(root / "giga_hamam.zip", "w", ZIP_DEFLATED) as z:
            z.writestr("baseline_results.txt", data)
        return
    train(model, Split("train_data.csv", tok), Split("validation_data_labeled.csv", tok), root, args.smoke)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["unsloth", "peft"], default="unsloth")
    parser.add_argument("--rank", type=int, choices=[32, 64], default=32)
    parser.add_argument("--batch-size", type=int, choices=[8, 16], default=8,
                        help="Mentions per optimizer update. Use the same setting for --final.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.backend == "unsloth":
        import unsloth  # Must precede transformers and peft.
    import torch
    from transformers import get_linear_schedule_with_warmup
    from hamam import HERE, Hamam, Split, tokenizer
    main()
