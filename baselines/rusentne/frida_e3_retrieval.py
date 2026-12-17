"""E5 retrieval of one labeled RuSentNE demonstration per class."""

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

MODEL = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"
LABELS = (-1, 0, 1)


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


def retrieve(train, queries, device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION).to(device).eval()
    train_texts = [_marked(r) for r in train.itertuples()]
    query_texts = [_marked(r) for r in queries.itertuples()]
    if query_texts == train_texts:
        # E3b: reuse each train vector for both sides of the similarity matrix.
        vectors = _embed(train_texts, tokenizer, model, device)
        return select(train, queries, vectors @ vectors.T)
    vectors = _embed(train_texts + query_texts, tokenizer, model, device)
    n = len(train)
    return select(train, queries, vectors[n:] @ vectors[:n].T)


def select(train, queries, similarities):
    """Choose one neighbor per class, excluding the query and earlier demo texts."""
    result = np.empty((len(queries), len(LABELS)), dtype=np.int64)
    keys = [_key(s) for s in train.sentence]
    for col, label in enumerate(LABELS):
        ids = np.flatnonzero(train.label.to_numpy() == label)
        for qi, sentence in enumerate(queries.sentence):
            used = {_key(sentence), *(keys[i] for i in result[qi, :col])}
            ranked = ids[np.argsort(-similarities[qi, ids], kind="stable")]
            for idx in ranked:
                if keys[idx] not in used:
                    result[qi, col] = idx
                    break
            else:
                raise ValueError(f"No eligible training example for label {label}")
    return result
