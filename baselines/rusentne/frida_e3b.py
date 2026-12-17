"""Fit class weights on train and evaluate cached few-shot predictions."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from frida_e2_search import CLASSES, HERE, fit_weights, metrics

DATA = HERE.parents[1] / "data/rusentne"
OUTPUTS = {
    "e3_fixed": "frida_e3b_fixed",
    "e3_dynamic": "frida_e3b_dynamic",
    "e3c_hybrid": "frida_e3c_hybrid_weighted",
}


def read_tsv(path):
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def check_cache(cache, queries, train, config):
    if not np.array_equal(cache.row_id, queries.index) or not cache[
        ["entity", "label"]
    ].equals(queries[["entity", "label"]]):
        raise ValueError("Cache does not match RuSentNE row order or labels")
    probs = cache[CLASSES].to_numpy(dtype=float)
    if (probs < 0).any() or not np.allclose(probs.sum(1), 1):
        raise ValueError("Invalid cached probabilities")
    if not np.array_equal(cache.prediction, probs.argmax(1) - 1):
        raise ValueError("Expected unweighted E3 predictions")

    ids = cache[[f"demo_{c}" for c in CLASSES]].to_numpy()
    if (
        not np.issubdtype(ids.dtype, np.integer)
        or (ids < 0).any()
        or (ids >= len(train)).any()
    ):
        raise ValueError("Invalid demonstration index")
    if not (train.label.to_numpy()[ids] == [-1, 0, 1]).all():
        raise ValueError("Expected one demonstration per class, in label order")

    def normalized(frame):
        return frame.sentence.str.casefold().str.split().str.join(" ").to_numpy()

    texts, targets = normalized(train), normalized(queries)
    for target, selected in zip(targets, ids, strict=True):
        if len({target, *texts[selected]}) != 4:
            raise ValueError("Repeated demonstration or query sentence")
    if config["experiment"] == "e3_fixed":
        fixed = np.array(config["train_row_ids"])
        expected = np.where(
            targets[:, None] == texts[fixed], config.get("backup_row_ids", fixed), fixed
        )
        if not np.array_equal(ids, expected):
            raise ValueError("Unexpected fixed demonstration selection")
    return probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=OUTPUTS)
    parser.add_argument("--stage", required=True, choices=["fit", "eval"])
    args = parser.parse_args()
    folder = HERE / f"frida_{args.source}"
    out = HERE / OUTPUTS[args.source]
    train_path = folder / "train.tsv"
    train_config = json.loads((folder / "train_config.json").read_text())
    if train_config["experiment"] != args.source:
        raise ValueError("Training experiment mismatch")
    train = read_tsv(DATA / "train_data.csv")
    if args.stage == "fit":
        probs = check_cache(read_tsv(train_path), train, train, train_config)
        fit_weights(train.label.to_numpy(), probs, train_path, out, source=args.source)
        return

    fitted = json.loads((out / "weights.json").read_text())
    if (
        fitted["source"] != args.source
        or fitted["train_sha256"] != hashlib.sha256(train_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Training cache or source differs from fitted weights")
    weights = np.array([fitted[k] for k in CLASSES])
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Invalid class weights")
    config = json.loads((folder / "config.json").read_text())
    for key in (
        "experiment",
        "model",
        "revision",
        "question",
        "state_template",
        "demo_template",
        "train_row_ids",
        "encoder",
        "encoder_revision",
        "retrieval",
    ):
        if config.get(key) != train_config.get(key):
            raise ValueError(f"Train and validation differ in {key}")
    val = read_tsv(DATA / "validation_data_labeled.csv")
    result = read_tsv(folder / "validation.tsv")
    probs = check_cache(result, val, train, config)
    y = val.label.to_numpy()
    before = result.prediction.to_numpy()
    after = (probs * weights).argmax(1) - 1
    report = {
        "source": args.source,
        "model": config["model"],
        "revision": config["revision"],
        "weights": dict(zip(CLASSES, weights, strict=True)),
        "rows": len(val),
        "labels": [-1, 0, 1],
        "before": metrics(y, before),
        **metrics(y, after),
    }
    result["prediction_before"] = before
    result["prediction"] = after
    result.to_csv(out / "validation.tsv", sep="\t", index=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
