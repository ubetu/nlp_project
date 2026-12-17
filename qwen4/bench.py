"""Timed zero-shot probes on a fixed random subset of train. Does not write E0."""
import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from urllib.request import urlopen

from evaluate import metrics
from run import HERE, OPTIONS, predict, read


def benchmark(rows, workers, effort, budget, engine, seed):
    options = OPTIONS.copy()
    if effort != "none":
        options.pop("chat_template_kwargs")
        options.update(reasoning_effort=effort, max_tokens=budget * 2 + 128,
                       reasoning_budget_tokens=budget)
    local = threading.local()

    def task(row):
        if not hasattr(local, "conn"):
            local.conn = HTTPConnection("127.0.0.1", 8080, timeout=180)
        stats = {}
        try:
            label, _ = predict(local.conn, row, options, stats)
        except ValueError as exc:
            print(str(exc)[:100], flush=True)
            label = None
        return label, stats

    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(task, rows))
    elapsed = time.perf_counter() - start
    pairs = [(int(row["label"]), p) for row, (p, _) in zip(rows, answers) if p is not None]
    m = metrics(pairs) if pairs else {}
    stats = [s for _, s in answers]
    rec = dict(slots=engine.get("batch_slots_granted", 1), workers=workers,
               spec=engine["spec"], context=engine["max_context"],
               cached_avg=round(sum(s["prompt_tokens_details"]["cached_tokens"]
                                    for s in stats)/len(rows), 1),
               effort=effort, budget=budget if effort != "none" else 0,
               seed=seed, n=len(rows), errors=len(rows)-len(pairs), seconds=round(elapsed, 3),
               rows_s=round(len(pairs)/elapsed, 3),
               input_s=round(sum(s["prompt_tokens"]-s["prompt_tokens_details"]["cached_tokens"]
                                 for s in stats)/elapsed, 1),
               output_s=round(sum(s["completion_tokens"] for s in stats)/elapsed, 1),
               thinking_avg=round(sum(s["completion_tokens_details"]["reasoning_tokens"]
                                      for s in stats)/len(rows), 1),
               pn=round(100*m["f1_pn"], 2) if m else None,
               macro=round(100*m["f1_macro"], 2) if m else None)
    print(rec, flush=True)
    rec["predictions"] = [p for p, _ in answers]
    with (HERE / "bench.jsonl").open("a", encoding="utf8") as f:
        print(json.dumps(rec), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--effort", nargs="+", choices=["none", "low", "high", "max"], default=["none"])
    parser.add_argument("--budget", type=int, default=96)
    args = parser.parse_args()
    rows = read("train_data.csv")
    if not (1 <= args.n <= len(rows) and args.budget > 0 and all(1 <= w <= 64 for w in args.workers)):
        parser.error("Invalid sample size, worker count or token budget")
    random.Random(args.seed).shuffle(rows)
    conn = HTTPConnection("127.0.0.1", 8080, timeout=180)
    for row in rows[-3:]:
        predict(conn, row, OPTIONS)
    conn.close()
    with urlopen("http://127.0.0.1:8080/metrics") as r:
        engine = json.load(r)["engine"]
    for effort in args.effort:
        for workers in args.workers:
            benchmark(rows[:args.n], workers, effort, args.budget, engine, args.seed)
