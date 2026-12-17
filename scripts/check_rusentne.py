"""Evaluate the original RuSentNE validation predictions without training a model."""

import csv
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "data/rusentne" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def report(name, pairs):
    gold, pred = zip(*pairs)
    scores = []
    for label in (-1, 1, 0):
        tp = sum(y == p == label for y, p in pairs)
        denominator = gold.count(label) + pred.count(label)
        scores.append(200 * tp / denominator if denominator else 0)
    accuracy = 100 * sum(y == p for y, p in pairs) / len(pairs)
    metrics = [*scores, sum(scores[:2]) / 2, sum(scores) / 3, accuracy]
    print(name, len(pairs), *(f"{v:.2f}" for v in metrics), sep="\t")


def main():
    train = read("train_data.csv")
    dev = read("validation_data_labeled.csv")
    test = read("final_data.csv")
    assert [dict(row, label="") for row in dev] == read("validation_data.csv")
    sentences = []
    for name, rows in [("train", train), ("dev", dev), ("final", test)]:
        labels = defaultdict(set)
        for row in rows:
            start = int(row["entity_pos_start_rel"])
            end = int(row["entity_pos_end_rel"])
            assert row["sentence"][start:end] == row["entity"]
            labels[row["sentence"]].add(row.get("label"))
        sentences.append(set(labels))
        mixed = sum(len(v) > 1 for v in labels.values()) if name != "final" else "?"
        print(name, "sentences", len(labels), "multiple labels", mixed)
    a, b, c = sentences
    print("Shared sentences train/dev, train/final, dev/final:", len(a & b), len(a & c), len(b & c))

    def mentions(rows):
        return {(r["sentence"], r["entity_pos_start_rel"], r["entity_pos_end_rel"]) for r in rows}

    print("Shared mentions train/dev:", len(mentions(train) & mentions(dev)))
    with ZipFile(ROOT / "baselines/rusentne/baseline_submission.zip") as archive:
        predictions = list(map(int, archive.read("baseline_results.txt").splitlines()))
    assert set(predictions) <= {-1, 0, 1}
    pairs = [(int(r["label"]), p) for r, p in zip(dev, predictions, strict=True)]
    print("sample\tn\tF1-\tF1+\tF1_0\tPN\tPN0\tAcc")
    report("neutral", [(y, 0) for y, _ in pairs])
    report("all", pairs)
    for seen in (True, False):
        subset = [pair for r, pair in zip(dev, pairs) if (r["sentence"] in a) == seen]
        report("seen" if seen else "unseen", subset)


if __name__ == "__main__":
    main()
