"""Frozen ruRoBERTa token cache shared by E9d and E9e, extracted on Colab."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import frida_e5 as e5

MODEL = "ai-forever/ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
CACHE = e5.ROOT / "runs/e9-cache"
RADIUS = 32


def relative_positions(offsets, start, end):
    """Signed distance to the closest token overlapping the target span."""
    bounds = np.asarray(offsets, dtype=np.int64)
    if start < 0 or end <= start or not len(bounds):
        raise ValueError("Invalid target span")
    a, b = bounds.T
    hit = np.flatnonzero((a < end) & (b > start) & (a < b))
    if not len(hit):
        raise ValueError("No target token")
    ids = np.arange(len(a))
    return np.clip(ids - ids.clip(hit[0], hit[-1]), -RADIUS, RADIUS).astype(np.int8)


def prepare(tokenizer, frames):
    sentences = pd.concat([frame.sentence for frame in frames], ignore_index=True)
    index, unique = pd.factorize(sentences, sort=False)
    enc = tokenizer(unique.tolist(), add_special_tokens=False, return_offsets_mapping=True)
    ids = enc.input_ids
    lengths = np.array(list(map(len, ids)))
    if lengths.min() < 5 or lengths.max() > 510:
        raise ValueError("Unexpected token length for TextCNN or ruRoBERTa")
    distances = np.zeros((len(index), lengths.max()), np.int8)
    for i, row in enumerate(pd.concat(frames, ignore_index=True).itertuples()):
        a, b = row.entity_pos_start_rel, row.entity_pos_end_rel
        if row.sentence[a:b] != row.entity:
            raise ValueError(f"Bad entity span at row {i}")
        k = index[i]
        distances[i, :lengths[k]] = relative_positions(enc.offset_mapping[k], a, b)
    return ids, np.r_[0, lengths.cumsum()], index, distances


@torch.inference_mode()
def extract(tokenizer, model, ids, starts):
    # Right padding uses the tokenizer ID. Attention masks mark only real tokens.
    vectors = np.empty((starts[-1], model.config.hidden_size), dtype=np.float16)
    order = np.argsort(np.diff(starts), kind="stable")
    for first in range(0, len(order), 32):
        rows = order[first:first + 32]
        seqs = [[tokenizer.cls_token_id, *ids[i], tokenizer.sep_token_id] for i in rows]
        batch = tokenizer.pad({"input_ids": seqs}, padding=True, return_tensors="pt")
        hidden = model(**batch.to("cuda")).last_hidden_state.cpu().numpy()
        for j, i in enumerate(rows):
            lo, hi = starts[i:i + 2]
            vectors[lo:hi] = hidden[j, 1:1 + hi - lo]
        if first % 1024 == 0:
            print(f"encoded {first + len(rows)}/{len(ids)}", flush=True)
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite ruRoBERTa features")
    return vectors


def identity():
    return {
        "model": MODEL, "revision": REVISION, "radius": RADIUS,
        "data": {k: e5.sha256(e5.DATA / path) for k, path in e5.SPLITS.items()},
        "code_sha256": e5.sha256(__file__),
    }


def load_cache(folder=CACHE):
    info = e5.read_json(folder / "manifest.json")
    path = folder / "tokens.npz"
    if info["source"] != identity() or info["sha256"] != e5.sha256(path):
        raise ValueError("Token cache identity or checksum mismatch")
    with np.load(path) as arrays:
        return {k: arrays[k] for k in arrays.files}, info


def build(folder):
    from transformers import AutoModel, AutoTokenizer

    if (folder / "manifest.json").exists():
        _, info = load_cache(folder)
        print("Reusing verified cache", info["sha256"])
        return
    start = time.monotonic()
    frames = [e5.load_split(split) for split in ("train", "validation")]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ids, starts, index, distances = prepare(tokenizer, frames)
    print(len(index), len(ids), starts[-1], flush=True)
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, add_pooling_layer=False
    ).eval().requires_grad_(False).to("cuda")
    vectors = extract(tokenizer, model, ids, starts)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tokens.npz"
    e5.atomic_write(path, lambda tmp: np.savez(
        tmp, vectors=vectors, starts=starts, index=index, distances=distances
    ))
    info = {
        "source": identity(), "sha256": e5.sha256(path), "bytes": path.stat().st_size,
        "rows": [len(f) for f in frames], "sentences": len(ids), "tokens": len(vectors),
        "max_length": int(np.diff(starts).max()), "dtype": str(vectors.dtype),
        "dim": vectors.shape[1], "seconds": time.monotonic() - start,
        "device": torch.cuda.get_device_name(), "libraries": e5.library_versions(),
    }
    e5.write_json(folder / "manifest.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    build(parser.parse_args().cache)
