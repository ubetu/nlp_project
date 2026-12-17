"""Run the two frozen E1 configurations on final_data.csv and build local ZIPs."""
import csv
import hashlib
import json
import time
from collections import Counter
from zipfile import ZIP_DEFLATED, ZipFile

from run import DATA, HERE, predictions, read


OUTPUT = HERE / "submissions"
INPUT = "final_data.csv"
MEMBER = "baseline_results.txt"


def checked_labels(path, rows):
    labels = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
                if (int(r["row_id"]) != i or r["entity"] != rows[i]["entity"]
                        or r["prediction"] not in ("-1", "0", "1")
                        or r["retry"] not in ("0", "1")):
                    raise ValueError(f"Invalid checkpoint {path} row {i}")
                labels.append(r["prediction"])
    return labels


def prepare(name, source, rows):
    cfg = json.loads((HERE / source / "config.json").read_text(encoding="utf-8"))
    cfg["sha256"] = hashlib.sha256((DATA / INPUT).read_bytes()).hexdigest()
    cfg["input"] = INPUT
    folder = OUTPUT / name
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "config.json"
    if meta.exists():
        if json.loads(meta.read_text(encoding="utf-8")) != cfg:
            raise ValueError(f"Configuration changed for {name}")
    else:
        meta.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    path = folder / "predictions.tsv"
    start = len(checked_labels(path, rows))
    stats = {}
    t = time.monotonic()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        if not f.tell():
            writer.writerow(["row_id", "entity", "prediction", "negative", "neutral", "positive",
                             "thinking_tokens", "completion_tokens", "retry"])
        answers = predictions(rows[start:], cfg["options"], cfg["workers"], stats, cfg["prompt"])
        for i, (label, scores) in enumerate(answers, start):
            row = rows[i]
            usage = stats.pop(id(row))
            writer.writerow([i, row["entity"], label, *scores,
                             usage["completion_tokens_details"]["reasoning_tokens"],
                             usage["completion_tokens"], int(usage.get("retry", False))])
            f.flush()
            if (i + 1) % 200 == 0 or i + 1 == len(rows):
                print(f"{name} {i+1}/{len(rows)} {time.monotonic()-t:.1f}s", flush=True)

    labels = checked_labels(path, rows)
    if len(labels) != len(rows):
        raise ValueError("Incomplete predictions")
    archive = OUTPUT / f"{name}.zip"
    payload = "".join(s + "\r\n" for s in labels).encode("ascii")
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        z.writestr(MEMBER, payload)
    with ZipFile(archive) as z:
        if z.namelist() != [MEMBER] or z.testzip() or z.read(MEMBER) != payload:
            raise ValueError(f"Invalid ZIP {archive}")
    print(archive.name, Counter(labels), flush=True)


if __name__ == "__main__":
    final = read(INPUT)
    if len(final) != 1947 or "label" in final[0]:
        raise ValueError("Unexpected RuSentNE final split")
    prepare("S01_qwen4_ru", "few_shot_high", final)
    prepare("S02_qwen4_en", "few_shot_en_high", final)
