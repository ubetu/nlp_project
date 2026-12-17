"""Compare saved E5a/E5b holdout predictions without touching validation."""

import argparse

import numpy as np

from frida_e2_search import grid_search, metrics
from frida_e5 import (
    SEED,
    _split_folds,
    load_folds,
    load_split,
    read_json,
    run_dir,
    sentence_groups,
    sha256,
    write_json,
)


def crossfit(y, probs, inner):
    """Fit class weights on other sentence groups of this same outer holdout."""
    grid = np.geomspace(0.125, 8, 401)
    pred = np.empty_like(y)
    weights = []
    for k in np.unique(inner):
        test = inner == k
        _, (i, j) = grid_search(y[~test], probs[~test], grid)
        w = [grid[i], 1.0, grid[j]]
        weights.append(w)
        pred[test] = (probs[test] * w).argmax(1) - 1
    return pred, weights


def paired_delta(y, a, b, groups, repeats=10_000):
    """Bootstrap fixed paired predictions by sentence, using sufficient counts."""
    _, ids = np.unique(groups, return_inverse=True)
    n = ids.max() + 1
    counts = np.zeros((n, 2, 2, 2), dtype=np.int64)
    for i, pred in enumerate((a, b)):
        for j, label in enumerate((-1, 1)):
            hit, gold = pred == label, y == label
            np.add.at(counts[:, i, j, 0], ids, hit & gold)
            np.add.at(counts[:, i, j, 1], ids, hit.astype(int) + gold)
    rng = np.random.default_rng(SEED)
    diffs = np.empty(repeats)
    for start in range(0, repeats, 128):
        chunk = diffs[start : start + 128]
        sample = rng.integers(n, size=(len(chunk), n))
        total = counts[sample].sum(axis=1)
        scores = (total[..., 0] / np.maximum(total[..., 1], 1)).sum(axis=-1)
        chunk[:] = scores[:, 1] - scores[:, 0]
    return {
        "delta_f1_pn": metrics(y, b)["f1_pn"] - metrics(y, a)["f1_pn"],
        "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
    }


def compare(frame, predictions):
    groups = sentence_groups(frame)
    y = frame.label.to_numpy()
    result = {"rows": len(y), "groups": len(np.unique(groups))}
    for mode, (a, b) in predictions.items():
        result[mode] = {
            "e5a": metrics(y, a),
            "e5b": metrics(y, b),
            **paired_delta(y, a, b, groups),
        }
    result["raw_e5b_vs_crossfit_e5a"] = paired_delta(
        y, predictions["crossfit"][0], predictions["raw"][1], groups
    )
    return result


def pilot(run, folds, epoch):
    train = load_split("train")
    outer = load_folds(run)
    choice = read_json(run / "select/e5a/selection.json")
    digest = sha256(run / "folds.tsv")
    if digest != choice["folds_sha256"] or len(outer) != len(train):
        raise ValueError("Incompatible folds")
    if not folds or len(set(folds)) != len(folds) or not set(folds) <= set(outer):
        raise ValueError("Expected distinct existing folds")
    result = {
        "run_id": run.name,
        "folds_sha256": digest,
        "e5a": {key: choice[key] for key in ("lr", "epoch")},
        "e5b": {"epoch": epoch},
        "calibration": "3-way cross-fit within each holdout by sentence, E2 grid",
        "bootstrap": {"seed": SEED, "repeats": 10_000, "unit": "normalized sentence"},
    }
    combined = {mode: np.full((2, len(train)), -2) for mode in ("raw", "crossfit")}
    for fold in folds:
        mask = outer == fold
        frame = train.loc[mask]
        inner = _split_folds(frame, 3, SEED)
        path_a = run / f"e5a/fold{fold}/lr{choice['lr']:g}/epoch{choice['epoch']}.npy"
        path_b = run / f"e5b/fold{fold}/epoch{epoch}.npy"
        if read_json(path_b.parent / "config.json")["folds_sha256"] != digest:
            raise ValueError("E5b fold mismatch")
        weights = {}
        for i, path in enumerate((path_a, path_b)):
            p = np.load(path)
            if p.shape != (len(frame), 3) or (p < 0).any() or not np.allclose(p.sum(1), 1):
                raise ValueError(f"Invalid probabilities in {path}")
            combined["raw"][i, mask] = p.argmax(1) - 1
            pred, w = crossfit(frame.label.to_numpy(), p, inner)
            combined["crossfit"][i, mask] = pred
            weights[str(path.relative_to(run))] = {"sha256": sha256(path), "weights": w}
        block = compare(frame, {k: v[:, mask] for k, v in combined.items()})
        block["inputs"] = weights
        result[f"fold{fold}"] = block
    if len(folds) > 1:
        keep = np.isin(outer, folds)
        result["pooled"] = compare(train.loc[keep], {k: v[:, keep] for k, v in combined.items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--folds", nargs="+", type=int, required=True)
    parser.add_argument("--epoch", type=int, default=1)
    args = parser.parse_args()
    run = run_dir(args.run_id)
    output = run / "pilot" / f"folds-{'-'.join(map(str, args.folds))}-epoch{args.epoch}.json"
    write_json(output, pilot(run, args.folds, args.epoch))
    print(output)
