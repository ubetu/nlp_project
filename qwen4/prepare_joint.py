"""E2 stage 1. Build a frozen JSONL request set without Qwen4."""
import argparse
import json
import math
import re
from collections import Counter, defaultdict

from annotations import norm
from few_shot import GUIDE_EN
from run import HERE, LABELS, read

MODEL = "ai-sage/Giga-Embeddings-instruct-3B-0826"
REV = "b71168088212f0a13688514e4fc288a86106c4e4"
def split(final):
    if final:
        return HERE / "joint_final", "final_data.csv"
    return HERE / "joint", "validation_data.csv"


FIXED = (1201, 1121, 6186, 2660, 368, 4237)
PREFIX = "Instruct: Retrieve semantically similar text\nQuery: "
SYSTEM = """Classify every numbered mention in the last Russian news sentence according to RuSentNE.
Each opening marker [number:TYPE] and matching [/number] delimit one target. Targets can be nested. The same name may occur twice. Decide each mention separately, using the roles and relations between all participants.

""" + GUIDE_EN.split("\n\n", 1)[1].split("Examples from RuSentNE:")[0] + """Return only a JSON object mapping each target number (string) to one letter A, B or C. Include all target numbers exactly once. In demonstrations the letters after => are ordered by target number.

Fixed demonstrations:
"""


def group(rows):
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        a, b = int(r["entity_pos_start_rel"]), int(r["entity_pos_end_rel"])
        if r["sentence"][a:b] != r["entity"]:
            raise ValueError(f"Bad span at {i}")
        grouped[r["sentence"]].append((a, b, i, r["entity_tag"]))
    return [(s, sorted(v, key=lambda x: (x[0], -x[1], x[2]))) for s, v in grouped.items()]


def render(item, masked=False):
    s, spans = item
    markers = defaultdict(list)
    hidden = set()
    for j, (a, b, _, tag) in enumerate(spans, 1):
        markers[a].append(f"[{tag}]" if masked else f"[{j}:{tag}]")
        if masked:
            hidden.update(range(a, b))
        else:
            markers[b].insert(0, f"[/{j}]")
    return "".join("".join(markers.get(i, [])) + ("" if i in hidden else s[i:i+1])
                   for i in range(len(s) + 1))


def encode(texts):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the embedding stage")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModel.from_pretrained(MODEL, revision=REV, trust_remote_code=True,
                                      dtype=torch.bfloat16).eval().to("cuda")
    print(MODEL, torch.cuda.get_device_name(), flush=True)
    unique = sorted(set(texts), key=lambda s: (len(s), s))
    vectors = {}
    with torch.inference_mode():
        for start in range(0, len(unique), 64):
            strings = unique[start:start+64]
            inputs = tok([PREFIX + s for s in strings], padding=True, return_tensors="pt")
            inputs = {k: inputs[k].cuda() for k in ("input_ids", "attention_mask")}
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            batch = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
            if not np.isfinite(batch).all():
                raise ValueError("Nonfinite embedding")
            vectors.update(zip(strings, batch, strict=True))
            if start % 1024 == 0:
                print(f"Embedded {start+len(strings)}/{len(unique)}", flush=True)
    return np.stack([vectors[t] for t in texts])


def words(s):
    return re.findall(r"[а-яёa-z0-9]+", s.lower())


def bm25(docs, queries):
    import numpy as np
    index = defaultdict(list)
    tokens = [words(t) for t in docs]
    mean = sum(map(len, tokens)) / len(tokens)
    for i, doc in enumerate(tokens):
        for term, freq in Counter(doc).items():
            index[term].append((i, 2.5 * freq / (freq + 1.5 * (0.25 + 0.75 * len(doc) / mean))))
    for q in queries:
        scores = np.zeros(len(docs))
        for term in set(words(q)):
            posting = index[term]
            idf = math.log((len(docs) + 1) / (len(posting) + 0.5))
            for i, weight in posting:
                scores[i] += idf * weight
        yield scores


def rankings(docs, queries, vec):
    import numpy as np
    n = len(docs)
    dense = vec[n:] @ vec[:n].T
    for sim, sparse in zip(dense, bm25(docs, queries), strict=True):
        ranks = sim.argsort()[::-1].argsort()
        lexical = sparse.argsort()[::-1].argsort()
        score = 1 / (30 + ranks) + np.where(sparse > 0, 0.5 / (30 + lexical), 0)
        yield (-score).argsort().tolist()


def main():
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    out, source = split(parser.parse_args().final)
    train = read("train_data.csv")
    docs = group(train)
    queries = group(read(source))
    fixed = [next(i for i, (s, _) in enumerate(docs) if s == train[row]["sentence"]) for row in FIXED]
    keys = [norm(d[0]) for d in docs]
    if {keys[i] for i in fixed} & {norm(s) for s, _ in queries}:
        raise ValueError(f"Fixed demo overlaps {source}")
    letters = {str(y): letter for letter, y in LABELS.items()}
    examples = [render(item) + " => " + " ".join(letters[train[i]["label"]] for _, _, i, _ in item[1])
                for item in docs]
    system = SYSTEM + "\n".join(examples[i] for i in fixed)
    raw = [s for s, _ in docs + queries]
    masks = [render(item, True) for item in docs + queries]
    vec = encode(raw + masks)
    n = len(docs)
    searches = [rankings(v[:n], v[n:], mat) for v, mat in
                zip((raw, masks), np.split(vec, 2), strict=True)]
    out.mkdir(exist_ok=True)
    temp = out / "prompts.tmp"
    with temp.open("w", encoding="utf8") as f:
        for item, ranked, masked in zip(queries, *searches, strict=True):
            used = {norm(item[0]), *(keys[i] for i in fixed)}
            chosen = []
            for order in (ranked, masked):
                picks = []
                for i in order:
                    if keys[i] not in used:
                        used.add(keys[i])
                        picks.append(i)
                    if len(picks) == 8:
                        break
                chosen.extend(picks)
            if len(chosen) != 16:
                raise ValueError("Not enough demonstrations")
            extra = "\n".join(examples[i] for i in reversed(chosen))
            user = f"Additional demonstrations:\n{extra}\n\nClassify this sentence only:\n{render(item)}"
            record = dict(ids=[x[2] for x in item[1]], demos=[docs[i][1][0][2] for i in fixed + chosen],
                          messages=[dict(role="system", content=system), dict(role="user", content=user)])
            print(json.dumps(record, ensure_ascii=False), file=f)
    temp.replace(out / "prompts.jsonl")
    print(f"Saved {len(queries)} prompts", flush=True)


if __name__ == "__main__":
    main()
