"""E5 or hybrid E5 + target-weighted BM25 retrieval for RuSentNE."""

import re

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
LABELS = (-1, 0, 1)
HYBRID = {
    "method": "rrf",
    "rrf_k": 60,
    "bm25_k1": 1.2,
    "bm25_b": 0.75,
    "target_weight": 8,
}


def _marked(row):
    sentence = str(row.sentence)
    start, end = int(row.entity_pos_start_rel), int(row.entity_pos_end_rel)
    if not (0 <= start < end <= len(sentence)) or sentence[start:end] != str(
        row.entity
    ):
        raise ValueError(f"Invalid entity span at row {row.Index}")
    return f"query: {sentence[:start]}<target>{sentence[start:end]}</target>{sentence[end:]}"


def _key(text):
    return " ".join(str(text).casefold().split())


@torch.inference_mode()
def _embed(texts, tokenizer, model, device):
    chunks = []
    for start in tqdm(range(0, len(texts), 64), desc="E5"):
        batch = tokenizer(
            texts[start : start + 64],
            padding=True,
            truncation=False,
            return_tensors="pt",
        ).to(device)
        if batch["input_ids"].shape[1] > 512:
            raise ValueError("E5 input exceeds 512 tokens")
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        chunks.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu())
    return torch.cat(chunks).numpy()


def _terms(row):
    def words(text):
        return re.findall(r"\w+", text.casefold().replace("ё", "е"))

    start, end = row.entity_pos_start_rel, row.entity_pos_end_rel
    return (
        words(row.sentence[:start])
        + ["target:" + word for word in words(row.entity)]
        + words(row.sentence[end:])
    )


def bm25_scores(train, queries):
    """Fit IDF on train mentions only. Count each query term once."""
    vectorizer = CountVectorizer(analyzer=_terms, dtype=np.float64)
    docs = vectorizer.fit_transform(train.itertuples())
    query = vectorizer.transform(queries.itertuples())
    lengths = docs.sum(axis=1).A1
    k1, b = HYBRID["bm25_k1"], HYBRID["bm25_b"]
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    df = np.bincount(docs.indices, minlength=docs.shape[1])
    idf = np.log1p((len(train) - df + 0.5) / (df + 0.5))
    docs.data = (
        (k1 + 1)
        * docs.data
        * idf[docs.indices]
        / (docs.data + np.repeat(norm, np.diff(docs.indptr)))
    )
    target = np.char.startswith(
        vectorizer.get_feature_names_out().astype(str), "target:"
    )
    query.data[:] = np.where(target[query.indices], HYBRID["target_weight"], 1)
    return (query @ docs.T).toarray()


def _rrf(dense, lexical):
    """Equal-weight fusion on eligible candidates. Break fusion ties by E5."""
    order = np.argsort(-dense, kind="stable")
    k = HYBRID["rrf_k"]
    scores = 1.0 / (k + np.arange(1, len(order) + 1))
    lexical = lexical[order]
    matches = lexical > 0
    # Equal lexical scores share the mean rank. Nonmatches get no BM25 vote.
    _, inverse, counts = np.unique(
        -lexical[matches], return_inverse=True, return_counts=True
    )
    ranks = counts.cumsum() - (counts - 1) / 2
    scores[matches] += 1.0 / (k + ranks[inverse])
    return order[scores.argmax()]


def retrieve(train, queries, device, *, hybrid=False):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).to(device).eval()
    train_texts = [_marked(r) for r in train.itertuples()]
    query_texts = [_marked(r) for r in queries.itertuples()]
    if query_texts == train_texts:
        # E3b: reuse each train vector for both sides of the similarity matrix.
        vectors = _embed(train_texts, tokenizer, model, device)
        similarities = vectors @ vectors.T
    else:
        vectors = _embed(train_texts + query_texts, tokenizer, model, device)
        n = len(train)
        similarities = vectors[n:] @ vectors[:n].T
    lexical = bm25_scores(train, queries) if hybrid else None
    return select(train, queries, similarities, lexical)


def select(train, queries, similarities, lexical=None):
    """Choose one neighbor per class, excluding the query and earlier demo texts."""
    result = np.empty((len(queries), len(LABELS)), dtype=np.int64)
    keys, codes = np.unique([_key(s) for s in train.sentence], return_inverse=True)
    lookup = dict(zip(keys, range(len(keys)), strict=True))
    query_codes = [lookup.get(_key(s), -1) for s in queries.sentence]
    for col, label in enumerate(LABELS):
        ids = np.flatnonzero(train.label.to_numpy() == label)
        pool_codes = codes[ids]
        for qi, query_code in enumerate(query_codes):
            eligible = pool_codes != query_code
            for idx in result[qi, :col]:
                eligible &= pool_codes != codes[idx]
            candidates = ids[eligible]
            if not candidates.size:
                raise ValueError(f"No eligible training example for label {label}")
            dense = similarities[qi, candidates]
            best = (
                dense.argmax()
                if lexical is None
                else _rrf(dense, lexical[qi, candidates])
            )
            result[qi, col] = candidates[best]
    return result
