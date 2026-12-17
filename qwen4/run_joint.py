"""Replay E2 requests against Basalt and score validation or package test."""
import argparse
import csv
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPConnection, HTTPException
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

from annotations import norm
from evaluate import main as evaluate
from prepare_joint import split, MODEL, REV
from prepare_final import OUTPUT, MEMBER
from zipfile import ZipFile, ZIP_DEFLATED
from run import LABELS, read

LOCAL = threading.local()


def check_server(allow_ssd=False):
    with urlopen("http://127.0.0.1:8080/metrics", timeout=10) as response:
        metrics = json.load(response)
    engine = metrics["engine"]
    if engine.get("model") != "qwen4" or engine.get("batch_slots_granted", 0) < 16 or engine.get("spec", 0) < 2:
        raise RuntimeError("Load qwen4 with --max-running 16 --spec 8 before replay")
    start = datetime.fromtimestamp(metrics["started"])
    logs = (Path.home() / ".cache/basalt").glob("*/engine.log")
    for path in sorted(logs, key=lambda p: p.stat().st_mtime, reverse=True):
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 8_000_000))
            for line in reversed(f.read().decode(errors="replace").splitlines()):
                # The earlier RAM floor estimate precedes Basalt's RAM top-up.
                match = re.search(r"experts live in VRAM .*?file \(SSD\) ([0-9.]+) GiB \(([0-9.]+)%\)", line)
                if "basalt generate: RAM floor " in line:
                    break
                if not match:
                    continue
                stamp = datetime.strptime(f"{start.year}-{line[:14]}", "%Y-%m-%d %H:%M:%S")
                if stamp < start:
                    break
                print(line, flush=True)
                if max(map(float, match.groups())) and not allow_ssd:
                    raise RuntimeError("SSD expert spill. Reload Basalt after freeing RAM or pass --allow-ssd.")
                return
    if not allow_ssd:
        raise RuntimeError("No placement log for this session. Check engine.log or pass --allow-ssd.")


def classify(job):
    idx, record = job
    keys = [str(i+1) for i in range(len(record["ids"]))]
    schema = dict(type="object", properties={k: dict(type="string", enum=list(LABELS)) for k in keys},
                  required=keys, additionalProperties=False)
    if not hasattr(LOCAL, "conn"):
        LOCAL.conn = HTTPConnection("127.0.0.1", 8080, timeout=600)
    for attempt in range(3):
        budget = (256 if len(keys) == 1 else 384) + attempt * 128
        body = dict(model="qwen4", messages=record["messages"], reasoning_effort="high",
                    temperature=0, reasoning_budget_tokens=budget, max_tokens=budget*2+128,
                    response_format=dict(type="json_schema", json_schema=dict(
                        name="sentiment", strict=True, schema=schema)))
        try:
            LOCAL.conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
            response = LOCAL.conn.getresponse()
            raw = response.read()
            if response.status != 200:
                raise RuntimeError(raw[:300])
            data = json.loads(raw)
            answer = json.loads(data["choices"][0]["message"]["content"])
            if set(answer) != set(keys):
                raise ValueError("Wrong number of labels")
            return dict(index=idx, ids=record["ids"], labels=[LABELS[answer[k]] for k in keys],
                        usage=data["usage"], retry=attempt)
        except (KeyError, ValueError, TypeError, HTTPException, OSError):
            LOCAL.conn.close()
            if attempt == 2:
                raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-ssd", action="store_true")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    out, source = split(args.final)
    path = out / "prompts.jsonl"
    jobs = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    dev = read(source)
    train = read("train_data.csv")
    assert sorted(i for r in jobs for i in r["ids"]) == list(range(len(dev)))
    for r in jobs:
        s = dev[r["ids"][0]]["sentence"]
        assert all(dev[i]["sentence"] == s for i in r["ids"])
        assert len({norm(train[i]["sentence"]) for i in r["demos"]} | {norm(s)}) == 23
    cfg = dict(model=MODEL, revision=REV, prompts_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               generator="qwen4", effort="high", workers=16, budgets=[256,384])
    meta = out / "config.json"
    if meta.exists() and json.loads(meta.read_text()) != cfg:
        raise ValueError("Changed configuration")
    meta.write_text(json.dumps(cfg, indent=2))
    checkpoint = out / "answers.jsonl"
    saved = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            a = json.loads(line)
            assert jobs[a["index"]]["ids"] == a["ids"]
            saved[a["index"]] = a
    todo = [(i, job) for i, job in enumerate(jobs) if i not in saved]
    if todo:
        check_server(args.allow_ssd)
    t = time.monotonic()
    with checkpoint.open("a") as f, ThreadPoolExecutor(16) as pool:
        for future in as_completed([pool.submit(classify, job) for job in todo]):
            answer = future.result()
            print(json.dumps(answer), file=f, flush=True)
            saved[answer["index"]] = answer
            if len(saved) % 100 == 0 or len(saved) == len(jobs):
                print(len(saved), len(jobs), round(time.monotonic()-t, 1), flush=True)
    pred = {i:y for a in saved.values() for i,y in zip(a["ids"], a["labels"], strict=True)}
    if args.final:
        if len(dev) != 1947 or set(pred) != set(range(len(dev))) or not set(pred.values()) <= {-1, 0, 1}:
            raise ValueError("Invalid final predictions")
        with (out / "predictions.tsv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["row_id", "entity", "prediction"])
            writer.writerows((i, row["entity"], pred[i]) for i, row in enumerate(dev))
        payload = "".join(f"{pred[i]}\r\n" for i in range(len(dev))).encode("ascii")
        OUTPUT.mkdir(exist_ok=True)
        archive = OUTPUT / "S03_qwen4_joint.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            z.writestr(MEMBER, payload)
        with ZipFile(archive) as z:
            if z.namelist() != [MEMBER] or z.read(MEMBER) != payload:
                raise ValueError("Invalid ZIP")
        print(archive)
        return
    gold = read("validation_data_labeled.csv")
    with (out / "validation.tsv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["row_id","entity","label","prediction"])
        for i, r in enumerate(gold):
            assert dict(r, label="") == dev[i]
            writer.writerow([i, r["entity"], r["label"], pred[i]])
    evaluate(out)


if __name__ == "__main__":
    main()
