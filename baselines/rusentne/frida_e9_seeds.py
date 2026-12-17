"""Repeat the fixed E8/E9 configurations on identical splits with new training seeds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import frida_e5 as e5
import frida_e8 as e8
import frida_e9 as e9
from frida_e2_search import CLASSES, metrics


def fit(name, x, labels, tokens, fit_rows, test_rows, val):
    if name == "e8":
        holdout = x[test_rows] if test_rows is not None else val
        _, _, _, history = e8.train("norm", 1e-4, 4, x[fit_rows], labels[fit_rows], holdout)
        return history[-1]
    model, mean, scale, history = e9.train(
        name, 1e-4, 4, x, labels, tokens, fit_rows, test_rows
    )
    if test_rows is not None:
        return history[-1]
    z = e8.joint((val - mean) / scale)
    return e9.predict(model, z, tokens, len(x) + np.arange(len(val)), shift=len(x))


def run(out, reference, seeds):
    arrays, manifest = e9.cache.load_cache()
    tokens = e9.Tokens(arrays, "cuda")
    frame = e5.load_split("train")
    y = frame.label.to_numpy()
    labels = torch.tensor(y + 1, device="cuda")
    x, _ = e8.cached("train", "cuda")
    val, _ = e8.cached("validation", "cuda")
    data = e5.load_split("validation")
    folds = e5.build_folds(frame, 3, 42)
    sources = {"e8": reference, **{k: out / k for k in e9.VARIANTS}}
    records = []
    for name, folder in sources.items():
        selection = e5.read_json(folder / "selection.json")
        cfg = selection["heads"]["norm"] if name == "e8" else selection
        if (cfg["epoch"], cfg["lr"]) != (4, 1e-4):
            raise ValueError("This check is for the fixed 4-epoch configurations")
        if name != "e8" and cfg["source"]["tokens"] != manifest["sha256"]:
            raise ValueError("Token cache changed")
        if not np.array_equal(pd.read_csv(folder / "oof.tsv", sep="\t").fold, folds):
            raise ValueError("Fold mismatch")
    for seed in seeds:
        # Only the initialization, dropout and batch order change, never the folds.
        e8.SEED = seed
        for name, folder in sources.items():
            dest = out / "repeats" / str(seed) / name
            dest.mkdir(parents=True, exist_ok=True)
            probs = np.full((len(frame), 3), np.nan, np.float32)
            for k in range(3):
                fit_rows, test_rows = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
                probs[test_rows] = fit(name, x, labels, tokens, fit_rows, test_rows, None)
            e8.check_probs(probs)
            weights = e8.calibrate(y, probs.astype(float), 401)
            p = fit(name, x, labels, tokens, np.arange(len(y)), None, val)
            e8.check_probs(p)
            after = (p * weights).argmax(1) - 1
            if seed == 42:
                ref = pd.read_csv(folder / "validation.tsv", sep="\t")
                ref_oof = pd.read_csv(folder / "oof.tsv", sep="\t")
                ref_weights = e5.read_json(folder / "selection.json")["weights"]
                fixed = (p * [ref_weights[k] for k in CLASSES]).argmax(1) - 1
                print("repeat check", name, "max dp OOF/val",
                      abs(probs - ref_oof[CLASSES].to_numpy()).max(),
                      abs(p - ref[CLASSES].to_numpy()).max(),
                      "flips with fixed / refit weights",
                      int((fixed != ref.prediction).sum()), int((after != ref.prediction).sum()),
                      flush=True)
            np.savez(dest / "probs.npz", oof=probs, validation=p)
            record = {
                "variant": name, "seed": seed,
                **dict(zip(CLASSES, weights)),
                "raw_f1_pn": metrics(data.label, p.argmax(1) - 1)["f1_pn"],
                "oof_raw_f1_pn": metrics(y, probs.argmax(1) - 1)["f1_pn"],
                **{k: v for k, v in metrics(data.label, after).items() if k != "confusion_matrix"},
            }
            records.append(record)
            print(record, flush=True)
            pd.DataFrame(records).to_csv(out / "seeds.tsv", sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=e5.ROOT / "runs/e9/cnn-v1")
    parser.add_argument("--reference", type=Path, default=e9.REFERENCE)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = parser.parse_args()
    run(args.out, args.reference, args.seeds)
