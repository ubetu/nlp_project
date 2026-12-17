"""Windows entry point. No full run or submission on import."""
import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

os.chdir(Path(__file__).resolve().parent)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["UNSLOTH_LORA_BASE_INT8"] = "0"

from model import load_model
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from data import HERE, MODEL, REV, Split


def score(y, logits):
    pred = logits.argmax(1)
    cm = torch.bincount(3*y + pred, minlength=9).reshape(3, 3)
    f1 = 200 * cm.diag() / (cm.sum(0)+cm.sum(1)).clamp_min(1)
    conf = logits.softmax(1).amax(1)
    return dict(f1_pn=f1[::2].mean().item(), macro=f1.mean().item(),
                ce=F.cross_entropy(logits, y).item(), accuracy=(pred == y).float().mean().item(),
                confidence=conf.mean().item(), errors_over_99=int(((pred != y) & (conf > .99)).sum()),
                confusion=cm.tolist())


def weights(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def save(model, path):
    tmp = path.with_suffix(".tmp")
    torch.save({n: p.detach().cpu() for n, p in weights(model).items()}, tmp)
    tmp.replace(path)


def restore(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.keys() != weights(model).keys():
        raise RuntimeError("Different LoRA configuration")
    model.load_state_dict(state, strict=False)


@torch.inference_mode()
def predict(model, split, size):
    model.eval()
    result = torch.full((len(split.rows), 3), float("nan"), device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        for rows in tqdm(split.batches(size), desc="Inference", leave=False):
            idx, ids, mask = split.batch(rows)
            result[idx] = model(ids, mask)
    if not result.isfinite().all():
        raise RuntimeError("Incomplete or nonfinite logits")
    return result.cpu()


def write_table(path, split, logits):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["row_id", "entity", "label", "prediction", "logit_neg", "logit_neu", "logit_pos"])
        for i, (row, x) in enumerate(zip(split.rows, logits, strict=True)):
            w.writerow([i, row["entity"], row.get("label", ""), int(x.argmax())-1, *x.tolist()])


def evaluate(model, dev, unseen, args, folder, best, step, epoch, train_metrics):
    start = time.monotonic()
    logits = predict(model, dev, args.eval_batch)
    gold = dev.gold.cpu()
    metrics = score(gold, logits)
    metrics.update(step=step, epoch=epoch, train=train_metrics,
                   unseen=score(gold[unseen], logits[unseen]), val_seconds=time.monotonic()-start)
    with (folder / "history.jsonl").open("a") as f:
        print(json.dumps(metrics), file=f)
    tqdm.write(f"Epoch {epoch:.2f} | PN {metrics['f1_pn']:.2f} | macro {metrics['macro']:.2f} | "
               f"unseen {metrics['unseen']['f1_pn']:.2f} | CE train/dev "
               f"{train_metrics['ce']:.4f}/{metrics['ce']:.4f} | accuracy {metrics['accuracy']:.2%} | "
               f"confidence {metrics['confidence']:.2%} | errors >99% {metrics['errors_over_99']}")
    for name, value in (("dev", metrics["f1_pn"]), ("unseen", metrics["unseen"]["f1_pn"]),
                        ("ce", -metrics["ce"])):
        if value > best.get(name, -math.inf):
            best[name] = value
            save(model, folder / f"{name}.pt")
            write_table(folder / f"{name}.tsv", dev, logits)
            (folder / f"{name}.json").write_text(json.dumps(metrics, indent=2))
    model.train()


def train(model, tok, args, folder):
    train_set = Split("train_data.csv", tok)
    dev = Split("validation_data_labeled.csv", tok)
    seen = {r["sentence"] for r in train_set.rows}
    fresh = torch.tensor([r["sentence"] not in seen for r in dev.rows])
    if int(fresh.sum()) != 840:
        raise ValueError("Unexpected unseen subset")
    params = list(weights(model).values())
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=.01, fused=True)
    num_steps = math.ceil(len(train_set.rows) / 16) * 6
    schedule = get_linear_schedule_with_warmup(opt, 1 if args.smoke else num_steps//10, num_steps)
    class_weight = torch.tensor([1., .5, 1.], device="cuda")
    step, best = 0, {}
    model.train()
    for epoch in range(6):
        batches = train_set.batches(16, shuffle=True)
        if args.smoke:
            longest = sorted(range(len(train_set.rows)), key=train_set.length.__getitem__)[-16:]
            batches = batches[:2] + [longest]
        totals = torch.zeros(4, device="cuda")
        n = 0
        progress = tqdm(batches, desc=f"Epoch {epoch+1}/6", disable=args.smoke)
        for j, rows in enumerate(progress, 1):
            opt.zero_grad(set_to_none=True)
            denom = class_weight[train_set.gold[rows]].sum()
            size = args.micro if max(train_set.length[i] for i in rows) <= 144 else max(1, args.micro//2)
            for k in range(0, len(rows), size):
                idx, ids, mask = train_set.batch(rows[k:k+size])
                y = train_set.gold[idx]
                with torch.autocast("cuda", torch.bfloat16):
                    x = model(ids, mask)
                    losses = F.cross_entropy(x, y, reduction="none", label_smoothing=.05)
                    loss = (losses * class_weight[y]).sum() / denom
                loss.backward()
                with torch.no_grad():
                    prob, pred = x.softmax(-1).max(1)
                    totals += torch.stack([F.cross_entropy(x, y, reduction="sum"), prob.sum(),
                                           (pred == y).sum(), loss.detach()])
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if args.smoke and not norm.item() > 0:
                raise RuntimeError("Missing adapter gradients")
            opt.step()
            schedule.step()
            step += 1
            n += len(rows)
            if args.smoke or j == 1 or j % 5 == 0:
                msg = dict(ce=round(totals[0].item()/n, 4), loss=round(totals[3].item()/j, 4),
                           lr=f"{schedule.get_last_lr()[0]:.2e}",
                           peak_GiB=round(torch.cuda.max_memory_allocated()/2**30, 2))
                if args.smoke:
                    print(step, msg, flush=True)
                else:
                    progress.set_postfix(**msg)
            if not args.smoke and j in (len(batches)//2, len(batches)):
                opt.zero_grad(set_to_none=True)
                ce, conf, correct, loss_sum = totals.tolist()
                evaluate(model, dev, fresh, args, folder, best, step, epoch+j/len(batches),
                         dict(ce=ce/n, confidence=conf/n, accuracy=correct/n, loss=loss_sum/j))
        if args.smoke:
            opt.zero_grad(set_to_none=True)
            model.eval()
            ids = sorted(range(len(dev.rows)), key=dev.length.__getitem__)[-args.eval_batch:]
            _, tokens, mask = dev.batch(ids)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                expected = model(tokens, mask)
                if not expected.isfinite().all():
                    raise ValueError("Nonfinite predictions")
                save(model, folder / "check.pt")
                for p in params:
                    p.zero_()
                restore(model, folder / "check.pt")
                torch.testing.assert_close(model(tokens, mask), expected)
            print("Smoke passed. Peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2))
            return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--micro", type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument("--eval-batch", type=int, choices=[4, 8, 16, 32], default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--final", choices=["dev", "ce", "unseen"])
    args = parser.parse_args()
    folder = HERE / ("smoke" if args.smoke else "checkpoints")
    folder.mkdir(exist_ok=True)
    if not args.final and not args.smoke and (folder / "history.jsonl").exists():
        raise FileExistsError(f"Existing run in {folder}")
    if args.final and not (folder / f"{args.final}.pt").exists():
        raise FileNotFoundError(f"Missing {args.final} checkpoint")
    random.seed(42)
    torch.manual_seed(42)
    model, tok = load_model()
    if not args.final:
        (folder / "config.json").write_text(json.dumps(dict(model=MODEL, revision=REV, **vars(args)), indent=2))
        train(model, tok, args, folder)
        return
    restore(model, folder / f"{args.final}.pt")
    test = Split("final_data.csv", tok)
    logits = predict(model, test, args.eval_batch)
    if len(logits) != 1947:
        raise ValueError("Unexpected test length")
    write_table(folder / f"final_{args.final}.tsv", test, logits)
    data = "".join(f"{y-1}\r\n" for y in logits.argmax(1).tolist()).encode("ascii")
    archive = folder / f"qwen35_9b_{args.final}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        z.writestr("baseline_results.txt", data)
    with ZipFile(archive) as z:
        if z.namelist() != ["baseline_results.txt"] or z.read("baseline_results.txt") != data:
            raise ValueError("ZIP verification failed")
    print(archive)


if __name__ == "__main__":
    main()
