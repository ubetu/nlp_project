"""Diagnostic repeated grouped CV of blending on dev. No production weights."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from e10 import OUT, ensembles, load, sentence_groups


def pn(y, preds):
    """F1-PN in percentage points, one candidate per column."""
    y = y[:, None]
    result = np.zeros(preds.shape[1])
    for label in (-1, 1):
        a, b = y == label, preds == label
        result += 100 * (a & b).sum(0) / np.maximum(a.sum() + b.sum(0), 1)
    return result


def interval(y, pred, groups):
    _, ids = np.unique(groups, return_inverse=True)
    total = np.zeros((ids.max()+1, 4), dtype=int)
    for j, k in enumerate((-1, 1)):
        a, b = y == k, pred == k
        np.add.at(total[:, j], ids, a & b)
        np.add.at(total[:, j+2], ids, a.astype(int) + b)
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(100):
        counts = total[rng.integers(len(total), size=(100, len(total)))].sum(1)
        samples.extend((100 * counts[:, :2] / np.maximum(counts[:, 2:], 1)).sum(1))
    return np.percentile(samples, [2.5, 97.5])


def main():
    frame = pd.read_csv("data/rusentne/validation_data_labeled.csv", sep="\t", keep_default_na=False)
    y = frame.label.to_numpy()
    groups = sentence_groups(frame)
    votes, logits = load(frame)
    fixed = {**votes, **dict(ensembles(votes, logits))}
    saved = pd.read_csv(OUT / "predictions.tsv", sep="\t")
    np.testing.assert_array_equal(saved.row_id, frame.index)
    np.testing.assert_array_equal(saved.label, y)
    np.testing.assert_array_equal(saved[list(fixed)], pd.DataFrame(fixed))
    p = np.stack([softmax(logits[k], axis=1) for k in "GQU"])
    grid = np.array([[1/3]*3] + [[i/20, j/20, (20-i-j)/20]
                                  for i in range(21) for j in range(21-i)])
    weighted = (grid @ p.reshape(3, -1)).reshape(len(grid), len(y), 3).argmax(2).T - 1
    equal = fixed["soft_GQU"]
    np.testing.assert_array_equal(weighted[:, 0], equal)
    pool = np.column_stack(list(fixed.values()))
    names = list(fixed)
    unseen = saved.unseen.to_numpy()
    summary, folds = [], []
    outputs = {"row_id": frame.index, "equal": equal}

    def record(method, seed, pred):
        def score(t, z, classes=(-1, 1)):
            return 100 * f1_score(t, z, average="macro", labels=list(classes), zero_division=0)
        value = score(y, pred)
        np.testing.assert_allclose(value, pn(y, pred[:, None])[0])
        summary.append(dict(method=method, seed=seed, pn=value, macro=score(y, pred, (-1, 0, 1)),
                            unseen=score(y[unseen], pred[unseen]), changed=(pred != equal).sum()))

    record("equal", -1, equal)
    for seed in range(42, 52):
        split = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        blend, choice, ids = np.full((3, len(y)), -2)
        for k, (fit, test) in enumerate(split.split(frame, y, groups)):
            if np.intersect1d(groups[fit], groups[test]).size or (ids[test] != -2).any():
                raise RuntimeError("Overlapping folds")
            i = pn(y[fit], weighted[fit]).argmax()
            j = pn(y[fit], pool[fit]).argmax()
            blend[test], choice[test], ids[test] = weighted[test, i], pool[test, j], k
            folds.append(dict(seed=seed, fold=k, rows=len(test), G=grid[i, 0], Q=grid[i, 1],
                              U=grid[i, 2], selected=names[j]))
        if (ids < 0).any():
            raise RuntimeError("Incomplete coverage")
        outputs[f"fold_{seed}"] = ids
        for method, pred in (("blend", blend), ("choice", choice)):
            record(method, seed, pred)
            outputs[f"{method}_{seed}"] = pred

    low, high = interval(y, equal, groups)
    summary[0].update(ci_low=low, ci_high=high)
    for name, rows in (("cv_scores", summary), ("cv_folds", folds), ("cv_predictions", outputs)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.tsv", sep="\t", index=False, na_rep="NA", float_format="%.8f")
    print(pd.DataFrame(summary).groupby("method").agg({"pn":["min","mean","max"],"macro":"mean","unseen":"mean"}))
    print("Fixed CI", low, high, "groups", len(set(groups)))
    print(pd.DataFrame(folds).selected.value_counts())


if __name__ == "__main__":
    main()
