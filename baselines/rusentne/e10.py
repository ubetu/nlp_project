"""E10a/b. Run on Colab from the repository root. No fitting on validation."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score

from frida_e5 import sentence_groups
from frida_e5_pilot import paired_delta

BASE = Path("baselines/rusentne")
FILES = {
    "G": "giga/checkpoints/unsloth/validation.tsv",
    "R": "giga/checkpoints/unsloth_r64_b16/validation.tsv",
    "Q": "qwen_llm/checkpoints/dev.tsv",
    "U": "qwen_llm/checkpoints/unseen.tsv",
    "J": "qwen4/joint/validation.tsv",
    "F": BASE / "frida_e9/e9d/validation.tsv",
    "E": BASE / "frida_e8/validation.tsv",
    "D": BASE / "frida_e9/e9e/validation.tsv",
}
OUT = BASE / "e10"
COLS = ["negative", "neutral", "positive"]
SETS = ["GQ", "GU", "GR", "GF", "GQU", "GQF", "GQE", "GQD", "GQJ",
        "GUJ", "GRQU", "GRQUF", "GQFJ", "GRQUJ", "GRQUFEDJ",
        "QU", "GQUF", "GQUE", "GQUJ"]  # follow-up ablations


def load(frame):
    votes, logits = {}, {}
    for key, file in FILES.items():
        df = pd.read_csv(file, sep="\t", keep_default_na=False)
        if (not np.array_equal(df.row_id, frame.index)
                or not df[["entity", "label"]].equals(frame[["entity", "label"]])
                or not df.prediction.isin([-1, 0, 1]).all()):
            raise ValueError(f"Invalid rows in {file}")
        votes[key] = df.prediction.to_numpy(dtype=int)
        if key == "J":
            continue
        if key in "FED":
            weights = json.loads(file.with_name("selection.json").read_text())["weights"]
            p = df[COLS].to_numpy()
            if (p < 0).any() or not np.allclose(p.sum(1), 1):
                raise ValueError(file)
            z = np.log(np.maximum(p, 1e-30)) + np.log([weights[k] for k in COLS])
        else:
            z = df[["logit_neg", "logit_neu", "logit_pos"]].to_numpy(dtype=float)
        if not np.isfinite(z).all() or not np.array_equal(z.argmax(1) - 1, votes[key]):
            raise ValueError(f"Score mismatch in {file}")
        logits[key] = z
    return votes, logits


def ensembles(votes, logits):
    for group in SETS:
        if "J" not in group:
            z = np.stack([logits[k] for k in group])
            yield "soft_" + group, softmax(z, axis=2).mean(0).argmax(1) - 1
            yield "logit_" + group, z.mean(0).argmax(1) - 1
        if len(group) >= 3:
            counts = sum(np.eye(3, dtype=int)[votes[k] + 1] for k in group)
            tied = (counts == counts.max(1, keepdims=True)).sum(1) > 1
            # Break ties among winners in declared model order.
            first = np.argmax(np.stack([counts[np.arange(len(v)), v + 1] == counts.max(1)
                                         for v in (votes[k] for k in group)]), axis=0)
            choice = np.choose(first, [votes[k] for k in group])
            yield "hard_" + group, np.where(tied, choice, counts.argmax(1) - 1)


def main():
    frame = pd.read_csv("data/rusentne/validation_data_labeled.csv", sep="\t", keep_default_na=False)
    train = pd.read_csv("data/rusentne/train_data.csv", sep="\t", keep_default_na=False)
    y = frame.label.to_numpy()
    unseen = ~frame.sentence.isin(train.sentence).to_numpy()
    groups = sentence_groups(frame)
    if len(y) != 2845 or unseen.sum() != 840:
        raise ValueError("Unexpected validation split")
    votes, logits = load(frame)
    OUT.mkdir(exist_ok=True)

    def save(name, rows):
        pd.DataFrame(rows).to_csv(OUT / (name + ".tsv"), sep="\t", index=False, na_rep="NA", float_format="%.5f")

    def scores(p):
        def f(a, b, labels=(-1, 1)):
            return 100 * f1_score(a, b, average="macro", labels=list(labels), zero_division=0)
        return dict(pn=f(y, p), macro=f(y, p, (-1, 0, 1)), unseen=f(y[unseen], p[unseen]),
                    seen=f(y[~unseen], p[~unseen]), errors=int((p != y).sum()))

    pairs = []
    for a, b in combinations(votes, 2):
        x, z = votes[a], votes[b]
        u, v = x != y, z != y
        pairs.append(dict(pair=a+b, disagree=(x != z).sum(), both_wrong=(u & v).sum(),
                          fixed_by_second=(u & ~v).sum(), lost_by_second=(~u & v).sum(),
                          error_corr=np.corrcoef(u, v)[0, 1]))
    save("pairs", pairs)
    oracles = []
    for group in SETS:
        covered = np.any([votes[k] == y for k in group], axis=0)
        # Diagnostic only. Fall back to the first model when none is correct.
        first = votes[group[0]]
        oracles.append(dict(group=group, rescued=(covered & (first != y)).sum(),
                            **scores(np.where(covered, y, first))))
    save("oracle", oracles)
    results = {**votes, **dict(ensembles(votes, logits))}
    rows = []
    for name, p in results.items():
        m = scores(p)
        if name in ("soft_GQ", "logit_GQ", "soft_GU", "soft_GQF", "hard_GQJ", "soft_GQU"):
            lo, hi = paired_delta(y, votes["G"], p, groups)["ci95"]
            m.update(ci_low=100*lo, ci_high=100*hi)
        rows.append(dict(model=name, **m))
    save("scores", rows)
    save("predictions", dict(row_id=frame.index, label=y, unseen=unseen, **results))
    print(pd.DataFrame(rows).sort_values("pn", ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
