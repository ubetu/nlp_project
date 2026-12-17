"""Compare saved predictions on identical validation rows."""

import argparse
import csv
import json
import random
from collections import defaultdict
from zipfile import ZipFile

from run import HERE, read

OUT = HERE / "zero_shot_high"
BASE = HERE.parent / "baselines/rusentne"
CLASSES = (-1, 0, 1)


def metrics(pairs):
    matrix = [[0] * 3 for _ in CLASSES]
    for y, p in pairs:
        matrix[y + 1][p + 1] += 1
    scores = {}
    for i, label in enumerate(CLASSES):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(r[i] for r in matrix)
        scores[label] = dict(support=support, predicted=predicted,
                             precision=tp / predicted if predicted else 0,
                             recall=tp / support if support else 0,
                             f1=2 * tp / (support + predicted) if support + predicted else 0)
    return dict(rows=len(pairs), f1_pn=(scores[-1]["f1"] + scores[1]["f1"]) / 2,
                f1_macro=sum(s["f1"] for s in scores.values()) / 3,
                accuracy=sum(y == p for y, p in pairs) / len(pairs),
                classes=scores, confusion_matrix=matrix)


def load(path, dev):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for i, (row, gold) in enumerate(zip(rows, dev, strict=True)):
        if (int(row["row_id"]) != i or row["entity"] != gold["entity"]
                or int(row["label"]) != int(gold["label"]) or int(row["prediction"]) not in CLASSES):
            raise ValueError(f"{path} row {i} mismatched")
    return rows


def paired_deltas(dev, models, repeats=2000):
    """Resample sentences with all their mentions. Each model gets the same draws."""
    groups = defaultdict(list)
    for i, r in enumerate(dev):
        groups[r["sentence"]].append(i)
    groups = list(groups.values())
    rng = random.Random(42)
    deltas = {name: [] for name in models if name != "Qwen4"}
    pairs = {name: [(int(r["label"]), p) for r, p in zip(dev, pred, strict=True)]
             for name, pred in models.items()}
    for _ in range(repeats):
        indices = [i for group in rng.choices(groups, k=len(groups)) for i in group]
        scores = {name: metrics([data[i] for i in indices])["f1_pn"]
                  for name, data in pairs.items()}
        for name in deltas:
            deltas[name].append(100 * (scores["Qwen4"] - scores[name]))
    return {name: [sorted(d)[int(repeats * p)] for p in (0.025, 0.975)] for name, d in deltas.items()}


def main(out=OUT):
    dev = read("validation_data_labeled.csv")
    train = {r["sentence"] for r in read("train_data.csv")}
    qwen = load(out / "validation.tsv", dev)
    frida = load(BASE / "frida_zeroshot/validation.tsv", dev)
    with ZipFile(BASE / "baseline_submission.zip") as archive:
        baseline = list(map(int, archive.read("baseline_results.txt").splitlines()))
    models = {"Qwen4": [int(r["prediction"]) for r in qwen],
              "FRIDA": [int(r["prediction"]) for r in frida], "RuBERT": baseline}
    if out.name == "joint":
        for version, folder in [("E1_EN", "few_shot_en_high"), ("E1_RU", "few_shot_high")]:
            models[version] = [int(r["prediction"]) for r in load(HERE / folder / "validation.tsv", dev)]
    if out.name.startswith("few_shot") or out.name == "joint":
        models["Qwen4_E0"] = [int(r["prediction"]) for r in load(OUT / "validation.tsv", dev)]
    if out.name == "few_shot_en_high":
        ru = load(HERE / "few_shot_high/validation.tsv", dev)
        models["Qwen4_RU"] = [int(r["prediction"]) for r in ru]
    targets = defaultdict(set)
    for row in dev:
        targets[row["sentence"]].add(row["label"])
    names = {(r["sentence"], int(r["entity_pos_start_rel"])) for r in dev
             if r["entity_tag"] == "PERSON"}
    subsets = defaultdict(list)
    for i, row in enumerate(dev):
        s = row["sentence"]
        subsets["all"].append(i)
        subsets["seen" if s in train else "unseen"].append(i)
        subsets[row["entity_tag"]].append(i)
        end = int(row["entity_pos_end_rel"])
        next_word = len(s) - len(s[end:].lstrip())
        if row["entity_tag"] == "PROFESSION" and end < next_word and (s, next_word) in names:
            subsets["title_before_name"].append(i)
        if len(targets[s]) > 1:
            subsets["different_labels"].append(i)
    result = {}
    for name, pred in models.items():
        pairs = [(int(r["label"]), p) for r, p in zip(dev, pred, strict=True)]
        result[name] = {}
        for key, idx in subsets.items():
            m = metrics([pairs[i] for i in idx])
            result[name][key] = m
            print(name, key, len(idx), *(round(m[k]*100, 2) for k in ("f1_pn", "f1_macro", "accuracy")))
        print(result[name]["all"]["confusion_matrix"])
    result["missing_token_scores"] = {
        k: sum(not row.get(k) for row in qwen) for k in ("negative", "neutral", "positive")
    }
    print(result["missing_token_scores"])
    if "Qwen4_E0" in models:
        result["paired_delta_pn_95pp"] = paired_deltas(dev, models)
        print(result["paired_delta_pn_95pp"])
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    with (out / "errors.tsv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["row_id", "seen", "entity_tag", "label", *models, "marked_sentence"])
        for i, r in enumerate(dev):
            if models["Qwen4"][i] == int(r["label"]):
                continue
            a, b = int(r["entity_pos_start_rel"]), int(r["entity_pos_end_rel"])
            s = r["sentence"]
            w.writerow([i, s in train, r["entity_tag"], r["label"], *(p[i] for p in models.values()),
                        f"{s[:a]}<target>{s[a:b]}</target>{s[b:]}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", choices=("joint", "few_shot_en_high", "few_shot_high", "few_shot_low", "few_shot_max",
                                         "few_shot_none", "zero_shot", "zero_shot_fast", "zero_shot_none",
                                         "zero_shot_high", "zero_shot_low", "zero_shot_max"),
                        default="zero_shot_high")
    main(HERE / parser.parse_args().out)
