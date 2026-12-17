"""Fit E2 class weights on cached E1b training predictions only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

HERE = Path(__file__).resolve().parent
TRAIN = HERE / "frida_e1b" / "train.tsv"
OUT = HERE / "frida_e2"
CLASSES = ["negative", "neutral", "positive"]


def grid_search(y, probabilities, grid):
    """Return F1-PN[negative index, positive index] and the best index pair."""
    neg, neutral, pos = probabilities.T
    weighted_pos = grid[:, None] * pos
    beats_neutral = weighted_pos > neutral
    true_neg, true_pos = y == -1, y == 1
    scores = np.empty((len(grid), len(grid)))

    # Each polar class contributes F1 / 2 = TP / (predicted + actual).
    # Vectorize over positive weights, keeping only one negative weight in RAM.
    for i, weight in enumerate(grid):
        weighted_neg = weight * neg
        # Match argmax in [-1, 0, 1] order, including exact ties.
        pred_neg = (weighted_neg >= neutral) & (weighted_neg >= weighted_pos)
        pred_pos = beats_neutral & (weighted_pos > weighted_neg)
        neg_term = (pred_neg & true_neg).sum(axis=1) / np.maximum(
            pred_neg.sum(axis=1) + true_neg.sum(), 1
        )
        pos_term = (pred_pos & true_pos).sum(axis=1) / np.maximum(
            pred_pos.sum(axis=1) + true_pos.sum(), 1
        )
        scores[i] = neg_term + pos_term

    best = np.argwhere(scores == scores.max())
    distance_sq = np.square(np.log(grid[best])).sum(axis=1)
    return scores, best[distance_sq.argmin()]


def metrics(y, pred):
    return {
        "f1_pn": f1_score(y, pred, labels=[-1, 1], average="macro", zero_division=0),
        "f1_macro": f1_score(
            y, pred, labels=[-1, 0, 1], average="macro", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y, pred, labels=[-1, 0, 1]).tolist(),
    }


def main():
    train = pd.read_csv(TRAIN, sep="\t", keep_default_na=False)
    source = pd.read_csv(
        HERE.parents[1] / "data/rusentne/train_data.csv",
        sep="\t",
        keep_default_na=False,
    )
    if not np.array_equal(train.row_id, source.index) or not train[
        ["entity", "label"]
    ].equals(source[["entity", "label"]]):
        raise ValueError(
            "Expected complete E1b predictions in train_data.csv row order"
        )
    y = train.label.to_numpy()
    probs = train[CLASSES].to_numpy(dtype=float)
    if np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("Invalid training probabilities")

    fit_weights(y, probs, TRAIN, OUT)


def fit_weights(y, probs, train_path, out, *, source=None):
    """Fit the same two-dimensional grid for each cached training run."""
    grid = np.geomspace(0.125, 8, 401)
    scores, (i, j) = grid_search(y, probs, grid)
    weights = np.array([grid[i], 1.0, grid[j]])
    result = {
        **dict(zip(CLASSES, weights, strict=True)),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "train_rows": len(y),
        "search": {
            "grid": "geomspace",
            "min": grid[0],
            "max": grid[-1],
            "steps_per_axis": len(grid),
            "objective": "f1_pn",
            "tie_break": "minimum L2 norm of log weights",
            "label_order": [-1, 0, 1],
        },
        "train_before": metrics(y, probs.argmax(axis=1) - 1),
        "train_after": metrics(y, (probs * weights).argmax(axis=1) - 1),
    }
    if source is not None:
        result["source"] = source
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "grid.npz", grid=grid, scores=scores)
    report = json.dumps(result, indent=2)
    (out / "weights.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
