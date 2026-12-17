"""E8: fit lightweight classifiers on frozen E5 features in Colab."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import frida_e5 as e5
from frida_e2_search import CLASSES, grid_search, metrics

HEADS = ("linear", "mlp", "norm", "residual", "shared", "two_stage")
SEED = 42
RATES = (1e-4, 3e-4)
EPOCHS = 10
BATCH = 128
WIDTH = 128
DROPOUT = 0.3
DECAY = 0.05
SOURCE = "e5-r8-seed42-v1"


def joint(x):
    neg, neutral, pos = x.unbind(1)
    return torch.cat((neg, neutral, pos, neg - neutral, pos - neutral), dim=1)


class Head(nn.Module):
    def __init__(self, kind, dim, base):
        super().__init__()
        if kind not in HEADS:
            raise ValueError(kind)
        self.kind = kind
        if kind == "residual":
            self.base = base.requires_grad_(False)
        if kind == "linear":
            self.net = nn.Linear(5 * dim, 3)
            return
        shared = kind == "shared"
        outputs = 1 if shared else 2 if kind == "two_stage" else 3
        self.net = nn.Sequential(
            nn.Linear(dim if shared else 5 * dim, WIDTH),
            nn.Identity() if kind == "mlp" else nn.LayerNorm(WIDTH),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(WIDTH, outputs),
        )
        if kind == "residual":
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, z):
        if self.kind == "shared":
            return self.net(z).squeeze(-1)
        raw = self.net(joint(z))
        if self.kind == "residual":
            return self.base(x).squeeze(-1) + raw
        if self.kind == "two_stage":
            # Log p(polar) + log p(sign | polar), in [-1, 0, +1] order.
            gate, sign = raw.unbind(-1)
            polar = F.logsigmoid(gate)
            return torch.stack(
                (polar + F.logsigmoid(-sign), F.logsigmoid(-gate), polar + F.logsigmoid(sign)), 1
            )
        return raw


def cached(split, device):
    features, manifest = e5.load_features(split)
    if (manifest["class_order"] != CLASSES or manifest["revision"] != e5.REVISION
            or manifest["split"] != split
            or manifest["data_sha256"] != e5.sha256(e5.DATA / e5.SPLITS[split])
            or not np.isfinite(features).all()):
        raise ValueError(f"Incompatible E5 cache: {split}")
    return torch.tensor(features, device=device), manifest


def normalize(x):
    # Fit a per-candidate, per-channel transform on the training partition only.
    std, mean = torch.std_mean(x, dim=0, correction=0)
    return mean, std.clamp_min(0.1)


def train(kind, lr, epochs, x, y, holdout=None):
    torch.manual_seed(SEED)
    mean, scale = normalize(x)
    z = (x - mean) / scale
    if holdout is not None:
        z_eval = (holdout - mean) / scale
    model = Head(kind, x.shape[-1], e5.make_head("cpu")).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=DECAY)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        gen = torch.Generator(device=x.device).manual_seed(SEED + epoch)
        for batch in torch.randperm(len(x), generator=gen, device=x.device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            out = model(x[batch], z[batch])
            loss = F.cross_entropy(out, y[batch])
            loss.backward()
            optimizer.step()
        if holdout is not None:
            model.eval()
            with torch.no_grad():
                history.append(model(holdout, z_eval).softmax(-1).cpu().numpy())
    return model.eval(), mean, scale, history


def check_probs(p):
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or np.any(p < 0) or not np.allclose(p.sum(1), 1)):
        raise ValueError("Invalid probabilities")


def calibrate(y, probs, steps):
    grid = np.geomspace(0.125, 8, steps)
    _, (i, j) = grid_search(y, probs, grid)
    return [float(grid[i]), 1.0, float(grid[j])]


def crossfit(y, p, folds, inner):
    # Never fit thresholds using labels of the groups being scored.
    pred = np.full(len(y), -2)
    for k in range(3):
        for j in range(3):
            fit = (folds == k) & (inner != j)
            test = (folds == k) & (inner == j)
            w = calibrate(y[fit], p[fit], 61)
            pred[test] = (p[test] * w).argmax(1) - 1
    if (pred == -2).any():
        raise ValueError("Incomplete cross-fit")
    return metrics(y, pred)


def score(y, p, folds, inner):
    check_probs(p)
    return {
        "raw": metrics(y, p.argmax(1) - 1),
        "crossfit": crossfit(y, p, folds, inner),
    }


def search(out, run, frame, x, manifest):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    folds = e5.load_folds(run)
    y = frame.label.to_numpy()
    labels = torch.tensor(y + 1, device=x.device)
    baseline = e5.read_json(run / "select/e5a/selection.json")
    oof = run / "select/e5a/oof.tsv"
    ref = pd.read_csv(oof, sep="\t")
    if (baseline["folds_sha256"] != e5.sha256(run / "folds.tsv")
            or baseline["oof_sha256"] != e5.sha256(oof)
            or not np.array_equal(ref.row_id, frame.index)
            or not np.array_equal(ref.fold, folds)
            or not np.array_equal(e5.build_folds(frame, 3, SEED), folds)):
        raise ValueError("Incompatible folds or OOF reference")
    inner = np.full(len(frame), -1)
    for k in range(3):
        inner[folds == k] = e5._split_folds(frame[folds == k], 3, SEED)
    summary = {"e5a": score(y, ref[CLASSES].to_numpy(), folds, inner)}
    candidates = []
    for kind in HEADS:
        best = None
        for lr in RATES:
            predictions = np.full((EPOCHS, len(y), 3), np.nan, np.float32)
            for k in range(3):
                test = torch.tensor(folds == k, device=x.device)
                _, _, _, history = train(kind, lr, EPOCHS, x[~test], labels[~test], x[test])
                predictions[:, folds == k] = np.stack(history)
            for epoch, p in enumerate(predictions, 1):
                check_probs(p)
                raw = metrics(y, p.argmax(1) - 1)
                candidates.append({"head": kind, "lr": lr, "epoch": epoch,
                                   "f1_pn": raw["f1_pn"], "f1_macro": raw["f1_macro"]})
                key = (raw["f1_pn"], -epoch, -lr)
                if best is None or key > best[0]:
                    best = (key, p.copy())
        (_, neg_epoch, neg_lr), p = best
        entry = {"lr": -neg_lr, "epoch": -neg_epoch, **score(y, p, folds, inner)}
        summary[kind] = entry
        np.save(out / f"{kind}.npy", p)
        print(kind, entry["epoch"], entry["lr"], entry["raw"]["f1_pn"],
              entry["crossfit"]["f1_pn"], round(time.monotonic() - start, 1), flush=True)
    winner = max(HEADS, key=lambda name: summary[name]["crossfit"]["f1_pn"])
    probs = np.load(out / f"{winner}.npy")
    pd.DataFrame(candidates).to_csv(out / "search.tsv", sep="\t", index=False)
    pd.DataFrame({"row_id": frame.index, "fold": folds, **dict(zip(CLASSES, probs.T))}).to_csv(
        out / "oof.tsv", sep="\t", index=False)
    w = calibrate(y, probs.astype(float), 401)
    choice = {
        "winner": winner, "heads": summary, "weights": dict(zip(CLASSES, w)),
        "fit_on_oof": metrics(y, (probs * w).argmax(1) - 1),
        "seed": SEED, "epochs_max": EPOCHS, "batch": BATCH, "width": WIDTH,
        "dropout": DROPOUT, "decay": DECAY, "rates": RATES,
        "model": e5.MODEL, "source_run": run.name, "manifest": manifest,
        "folds_sha256": baseline["folds_sha256"], "oof_sha256": e5.sha256(out / "oof.tsv"),
        "code_sha256": e5.sha256(__file__), "seconds": time.monotonic() - start,
        "device": torch.cuda.get_device_name(),
    }
    e5.write_json(out / "selection.json", choice)
    print("Selected", winner, w, flush=True)


def refit(out, run, frame, x, manifest):
    from frida_e8_eval import evaluate

    choice = e5.read_json(out / "selection.json")
    if (choice["manifest"] != manifest or choice["code_sha256"] != e5.sha256(__file__)
            or choice["folds_sha256"] != e5.sha256(run / "folds.tsv")
            or choice["oof_sha256"] != e5.sha256(out / "oof.tsv")):
        raise ValueError("Training inputs changed since selection")
    kind = choice["winner"]
    cfg = choice["heads"][kind]
    y = torch.tensor(frame.label.to_numpy() + 1, device=x.device)
    model, mean, scale, _ = train(kind, cfg["lr"], cfg["epoch"], x, y)
    state = {"model": model.cpu().state_dict(), "mean": mean.cpu(), "scale": scale.cpu()}
    torch.save(state, out / "head.pt")
    saved = torch.load(out / "head.pt", map_location=x.device, weights_only=True)
    restored = Head(kind, x.shape[-1], e5.make_head("cpu")).to(x.device)
    restored.load_state_dict(saved["model"])
    restored.eval()
    val, _ = cached("validation", x.device)
    with torch.inference_mode():
        z = (val - saved["mean"]) / saved["scale"]
        p = restored(val, z).softmax(-1).cpu().numpy()
    check_probs(p)
    data = e5.load_split("validation")
    result = data[["entity", "label"]].copy()
    result.insert(0, "row_id", data.index)
    result[CLASSES] = p
    result["prediction_before"] = p.argmax(1) - 1
    result["prediction"] = (p * [choice["weights"][k] for k in CLASSES]).argmax(1) - 1
    baseline = pd.read_csv(run / "refit/e5a/validation.tsv", sep="\t", keep_default_na=False)
    report = evaluate(data, frame, baseline, result)
    result.to_csv(out / "validation.tsv", sep="\t", index=False)
    e5.write_json(out / "metrics.json", report)
    print(kind, report["before"], report["after"], report["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "refit"))
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--out", type=Path, default=e5.ROOT / "runs/e8/heads-v1")
    args = parser.parse_args()
    features, info = cached("train", "cuda")
    stage = search if args.stage == "search" else refit
    stage(args.out, e5.run_dir(args.source), e5.load_split("train"), features, info)
