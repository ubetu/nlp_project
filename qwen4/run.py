"""Single-prompt RuSentNE validation on local Basalt. Python 3.12, stdlib only."""

import argparse
import csv
import hashlib
import json
import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/rusentne"
LABELS = {"A": -1, "B": 0, "C": 1}
PROMPT = """Определи тональность по отношению к конкретному упоминанию внутри <target>...</target> в одном новостном предложении. Учитывай оценку автора и высказывания участников, в том числе неявную оценку через действия и события. Различай источник и объект мнения. Оценивай только выделенное упоминание.
A — отрицательная оценка
B — нейтральное упоминание, оценка отсутствует
C — положительная оценка
Ответь одной латинской буквой A, B или C без пояснений."""
OPTIONS = dict(model="qwen4", temperature=0, max_tokens=1, reasoning_effort="none",
               chat_template_kwargs={"enable_thinking": False}, logprobs=True, top_logprobs=20)
FIELDS = ["row_id", "entity", "label", "prediction", "negative", "neutral", "positive"]


def read(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def predict(conn, row, options, stats=None, prompt=PROMPT):
    s = row["sentence"]
    a, b = int(row["entity_pos_start_rel"]), int(row["entity_pos_end_rel"])
    if s[a:b] != row["entity"]:
        raise ValueError("Entity span mismatch")
    marked = f"{s[:a]}<target>{s[a:b]}</target>{s[b:]}"
    if prompt != PROMPT:
        marked = f'{row["entity_tag"]} | {marked}'
    messages = [dict(role="system", content=prompt), dict(role="user", content=marked)]
    body = json.dumps(dict(options, messages=messages)).encode()
    for attempt in range(3):
        try:
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError(data[:500])
            break
        except (OSError, HTTPException):
            conn.close()
            if attempt == 2:
                raise
            time.sleep(1)
    result = json.loads(data)
    choice = result["choices"][0]
    if stats is not None:
        stats.update(result["usage"])
    token = (choice["message"].get("content") or "").strip()
    if token not in LABELS:
        raise ValueError(f"Missing or invalid class, finish_reason={choice.get('finish_reason')}")
    first = next(t for t in choice["logprobs"]["content"] if t["token"].strip())
    if first["token"].strip() != token:
        raise ValueError("Class and token mismatch")
    top = first["top_logprobs"]
    probs = {item["token"]: math.exp(item["logprob"]) for item in top}
    return LABELS[token], [probs.get(k, "") for k in LABELS]


def predictions(rows, options, workers, usage=None, prompt=PROMPT):
    local = threading.local()

    def task(row):
        if not hasattr(local, "conn"):
            local.conn = HTTPConnection("127.0.0.1", 8080, timeout=180)
        stats = {}
        try:
            answer = predict(local.conn, row, options, stats, prompt)
        except ValueError:
            if options["reasoning_effort"] == "none":
                raise
            retry = dict(options, reasoning_budget_tokens=192, max_tokens=512)
            answer = predict(local.conn, row, retry, stats, prompt)
            stats["retry"] = True
        if usage is not None:
            usage[id(row)] = stats
        return answer

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bound outstanding work and preserve checkpoint order even if replies arrive out of order.
        pending = deque()
        for row in rows:
            pending.append(pool.submit(task, row))
            if len(pending) >= 4 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Smoke test without saving")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--language", choices=("en", "ru"), help="Language of few-shot instructions")
    parser.add_argument("--effort", choices=("none", "low", "high", "max"), default="high")
    args = parser.parse_args()
    prompt = PROMPT
    if args.few_shot:
        from few_shot import EXAMPLES, build_prompt
        prompt = build_prompt(args.language or "ru")
    elif args.language:
        parser.error("--language requires --few-shot")
    limit = args.limit
    if not 1 <= args.workers <= 64 or (limit is not None and limit < 1):
        parser.error("Use 1–64 workers and a positive limit")
    options = OPTIONS.copy()
    if args.effort != "none":
        options.pop("chat_template_kwargs")
        options.update(reasoning_effort=args.effort, max_tokens=320, reasoning_budget_tokens=96)
    rows = read("validation_data_labeled.csv")
    if limit is not None:
        sample = rows[:limit]
        t = time.perf_counter()
        results = list(predictions(sample, options, args.workers, prompt=prompt))
        elapsed = time.perf_counter() - t
        for i, (pred, probs) in enumerate(results[:5]):
            print(i, sample[i]["label"], pred, probs)
        print(f"{len(sample)} rows, {args.workers} workers, {elapsed:.2f}s, {len(sample)/elapsed:.2f} rows/s")
        return
    mode = "few_shot" if args.few_shot else "zero_shot"
    if args.language == "en":
        mode += "_en"
    out = HERE / f"{mode}_{args.effort}"
    out.mkdir(exist_ok=True)
    meta = out / "config.json"
    cfg = dict(prompt=prompt, labels=LABELS, options=options, workers=args.workers,
               sha256=hashlib.sha256((DATA / "validation_data_labeled.csv").read_bytes()).hexdigest())
    if args.few_shot:
        cfg["train_row_ids"] = list(EXAMPLES)
        cfg["query_format"] = "{entity_tag} | {marked_sentence}"
    if meta.exists() and json.loads(meta.read_text(encoding="utf8")) != cfg:
        raise ValueError("Run configuration changed. Use a separate output directory.")
    if not meta.exists():
        meta.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf8")
    path = out / "validation.tsv"
    start = 0
    if path.exists():
        with path.open(encoding="utf8", newline="") as f:
            for i, prev in enumerate(csv.DictReader(f, delimiter="\t")):
                if int(prev["row_id"]) != i or prev["positive"] is None:
                    raise ValueError(f"Invalid checkpoint row {i}")
                start += 1
    t = time.monotonic()
    with path.open("a", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        if not f.tell():
            writer.writerow(FIELDS + ["thinking_tokens", "completion_tokens", "retry"])
        usage = {}
        for i, (pred, probs) in enumerate(predictions(rows[start:], options, args.workers, usage, prompt), start):
            row = rows[i]
            stats = usage.pop(id(row))
            writer.writerow([i, row["entity"], row["label"], pred, *probs,
                             stats["completion_tokens_details"]["reasoning_tokens"],
                             stats["completion_tokens"], int(stats.get("retry", False))])
            f.flush()
            if (i + 1) % 100 == 0 or i + 1 == len(rows):
                print(f"{i+1}/{len(rows)}  {time.monotonic()-t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
