"""Evaluate fixed E2 weights on cached FRIDA validation predictions."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from frida_e2_search import CLASSES, HERE, OUT, TRAIN, metrics

SOURCES = {
    "e0": HERE / "frida_zeroshot",
    "e1": HERE / "frida_e1",
    "e1b": TRAIN.parent,
    "e3_fixed": HERE / "frida_e3_fixed",
    "e3_dynamic": HERE / "frida_e3_dynamic",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=str.lower, choices=SOURCES, default="e1b")
    source = parser.parse_args().source
    directory = SOURCES[source]
    out = OUT if source == "e1b" else OUT / f"transfer_{source}"
    fitted = json.loads((OUT / "weights.json").read_text())
    if fitted["train_sha256"] != hashlib.sha256(TRAIN.read_bytes()).hexdigest():
        raise ValueError(
            "Training predictions changed since the search. Refit weights."
        )
    weights = np.array([fitted[key] for key in CLASSES])
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Expected finite, positive class weights")

    config = json.loads((TRAIN.parent / "config.json").read_text())
    train_config = json.loads((TRAIN.parent / "train_config.json").read_text())
    for key in ("model", "revision", "question"):
        if config[key] != train_config[key]:
            raise ValueError(f"E1b train and validation differ in {key}")
    baseline = json.loads((directory / "metrics.json").read_text())
    for key in ("model", "revision"):
        if baseline[key] != config[key]:
            raise ValueError(f"{source} and E1b differ in {key}")

    data_dir = HERE.parents[1] / "data/rusentne"
    val = pd.read_csv(
        data_dir / "validation_data_labeled.csv", sep="\t", keep_default_na=False
    )
    result = pd.read_csv(directory / "validation.tsv", sep="\t", keep_default_na=False)
    if not np.array_equal(result.row_id, val.index) or not result[
        ["entity", "label"]
    ].equals(val[["entity", "label"]]):
        raise ValueError(f"{source} predictions do not match validation rows")

    probs = result[CLASSES].to_numpy(dtype=float)
    if (probs < 0).any() or not np.allclose(probs.sum(axis=1), 1):
        raise ValueError("Invalid validation probabilities")
    before = result.prediction.to_numpy()
    if not np.array_equal(before, probs.argmax(axis=1) - 1):
        raise ValueError(f"Expected original {source} predictions")
    # Keep the original probabilities. Class weights only affect the decision.
    after = (probs * weights).argmax(axis=1) - 1
    y = val.label.to_numpy()
    train_sentences = pd.read_csv(
        data_dir / "train_data.csv", sep="\t", usecols=["sentence"]
    )
    unseen = ~val.sentence.isin(train_sentences.sentence).to_numpy()
    report = {
        "model": config["model"],
        "revision": config["revision"],
        "weights": dict(zip(CLASSES, weights, strict=True)),
        "rows": len(val),
        "labels": [-1, 0, 1],
        **metrics(y, after),
        source: metrics(y, before),
        "unseen_sentences": {
            "rows": int(unseen.sum()),
            source: metrics(y[unseen], before[unseen]),
            "e2": metrics(y[unseen], after[unseen]),
        },
    }
    if source != "e1b":
        report.update(source=source, weights_fitted_on="e1b_train")
    result[f"prediction_{source}"] = before
    result["prediction"] = after
    out.mkdir(exist_ok=True)
    result.to_csv(out / "validation.tsv", sep="\t", index=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
