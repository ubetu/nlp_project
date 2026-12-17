"""FRIDA Decisions V2 zero-shot and few-shot on RuSentNE."""

import argparse
import json
from functools import cache
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from transformers import pipeline

ROOT = Path(__file__).resolve().parents[2]
MODEL = "ai-forever/FRIDA-Decisions-V2-1.8B"
REVISION = "30dc5a7fe217d9b11a61866059c0d059ecb7cd38"
LABELS = {"negative": -1, "neutral": 0, "positive": 1}
QUESTION = {
    "type": "choice",
    "instructions": (
        "Определи тональность по отношению к сущности внутри <target>...</target>. "
        "Учитывай мнения автора и участников, а также последствия событий для этой сущности."
    ),
    "criteria": {
        "negative": "Отрицательная оценка или вред для сущности",
        "neutral": "Нейтральное упоминание, оценка отсутствует",
        "positive": "Положительная оценка или польза для сущности",
    },
}
E1_RULES = (
    "Определи, кто кого оценивает. Учитывай мнение автора, цитируемых лиц "
    "и отношение, выраженное через действия и реакции. "
    "Поддержка и признание указывают на положительное отношение, "
    "обвинение и осуждение — на отрицательное. "
    "Само по себе мнение сущности о других или последствие события для неё "
    "не выражает отношения к ней."
)
QUESTION_E1 = {
    **QUESTION,
    "instructions": "Как в предложении относятся к сущности в <target>...</target>? "
    + E1_RULES,
}
QUESTION_E1B = {
    **QUESTION,
    "instructions": (
        "Как в предложении относятся к сущности «{entity}», "
        "выделенной тегами <target>...</target>? "
    )
    + E1_RULES,
}
FEW_SHOT = ("e3_fixed", "e3_dynamic", "e3c_hybrid")
FIXED_IDS = (13, 50, 632)  # Samsung, Bloomberg, Армстронг
BACKUP_IDS = (220, 14, 368)  # Same classes, different sentences
CHUNK_SIZE = 64  # Qwen3.5 torch_chunk_gated_delta_rule
QUESTIONS = {
    "e0": QUESTION,
    "e1": QUESTION_E1,
    "e1b": QUESTION_E1B,
    **dict.fromkeys(FEW_SHOT, QUESTION_E1B),
}
SPLITS = {"train": "train_data.csv", "validation": "validation_data_labeled.csv"}
DEMO_TEMPLATE = "{state}\nОтвет: {label}"
STATE_TEMPLATE = "Примеры:\n{examples}\n\nЗадание:\n{state}"


def request(row, question=QUESTION):
    s = row.sentence
    a, b = row.entity_pos_start_rel, row.entity_pos_end_rel
    if s[a:b] != row.entity:
        raise ValueError(f"Invalid span at row {row.Index}")
    marked = f"{s[:a]}<target>{s[a:b]}</target>{s[b:]}"
    question = {
        **question,
        "instructions": question["instructions"].format(entity=s[a:b]),
    }
    return {"state": marked, "questions": {"sentiment": question}}


def add_demonstrations(items, queries, experiment, device):
    def key(text):
        return " ".join(text.casefold().split())

    train = pd.read_csv(
        ROOT / "data/rusentne" / SPLITS["train"], sep="\t", keep_default_na=False
    )
    config = {"state_template": STATE_TEMPLATE, "demo_template": DEMO_TEMPLATE}
    if experiment == "e3_fixed":
        # A training query may mention a different entity in a demo sentence.
        fixed_keys = [key(train.sentence.iat[i]) for i in FIXED_IDS]
        ids = [
            tuple(
                backup if demo == key(sentence) else idx
                for idx, backup, demo in zip(
                    FIXED_IDS, BACKUP_IDS, fixed_keys, strict=True
                )
            )
            for sentence in queries.sentence
        ]
        config["train_row_ids"] = FIXED_IDS
        config["backup_row_ids"] = BACKUP_IDS
    else:
        import frida_e3_retrieval as retrieval

        hybrid = experiment == "e3c_hybrid"
        ids = retrieval.retrieve(train, queries, device, hybrid=hybrid)
        config.update(encoder=retrieval.MODEL, encoder_revision=retrieval.REVISION)
        if hybrid:
            config["retrieval"] = retrieval.HYBRID

    rows = list(train.itertuples())
    for item, sentence, selected in zip(items, queries.sentence, ids, strict=True):
        examples = []
        seen = {key(sentence)}
        for name, idx in zip(LABELS, selected, strict=True):
            row = rows[idx]
            if row.label != LABELS[name] or key(row.sentence) in seen:
                raise ValueError(f"Invalid demonstration {idx} for {name}")
            seen.add(key(row.sentence))
            examples.append(
                DEMO_TEMPLATE.format(state=request(row)["state"], label=name)
            )
        item["state"] = STATE_TEMPLATE.format(
            examples="\n\n".join(examples), state=item["state"]
        )
    return pd.DataFrame(ids, columns=[f"demo_{name}" for name in LABELS]), config


def encode(decide, item):
    # Reuse the official template and candidate order from the pinned checkpoint.
    [(inputs, [question])] = decide.decision_config.prepare_inputs(
        item, decide.tokenizer
    )
    ids = inputs["input_ids"][0]
    _, prefix_end, *ends = inputs["marks"].tolist()
    options = {}
    start = prefix_end
    for name, end in zip(question.options, ends, strict=True):
        options[name] = torch.cat((ids[:prefix_end], ids[start:end]))
        start = end
    return [options[name] for name in LABELS]


def aligned_prefix_length(ids, shortest):
    """Share full chunks within each question, never across different questions."""
    grouped = ids.view(-1, len(LABELS), ids.size(1))
    differs = (grouped != grouped[:, :1]).any(dim=1).any(dim=0)
    # Keep a real token for each branch's final hidden state, even for equal inputs.
    first = differs.nonzero()
    common = min(shortest - 1, int(first[0, 0])) if first.numel() else shortest - 1
    return common // CHUNK_SIZE * CHUNK_SIZE


@torch.inference_mode()
def score_batch(model, sequences, pad_id, *, prefix_cache=True):
    lengths = [len(s) for s in sequences]
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    split = aligned_prefix_length(ids, min(lengths)) if prefix_cache else 0
    if split:
        prefix = ids[:: len(LABELS), :split].contiguous().to(model.device)
        state = model.backbone(input_ids=prefix, use_cache=True).cache
        # Fork both attention KV and recurrent/convolution states in class order.
        indices = torch.arange(len(prefix), device=model.device)
        state.reorder_cache(indices.repeat_interleave(len(LABELS)))
        tail = ids[:, split:].contiguous().to(model.device)
        hidden = model.backbone(
            input_ids=tail, cache=state, use_cache=True
        ).last_hidden_state
    else:
        hidden = model.backbone(
            input_ids=ids.to(model.device), use_cache=False
        ).last_hidden_state
    last = torch.tensor(lengths, device=model.device) - split - 1
    rows = torch.arange(len(sequences), device=model.device)
    logits = model.head(hidden[rows, last].float()).reshape(-1, len(LABELS))
    return logits.softmax(-1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=str.lower, choices=QUESTIONS, default="e0")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--prefix-cache", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size and --limit must be positive")
    data = pd.read_csv(
        ROOT / "data/rusentne" / SPLITS[args.split],
        sep="\t",
        nrows=args.limit,
        keep_default_na=False,
    )
    question = QUESTIONS[args.experiment]
    queries = data.drop(columns="label")
    items = [request(row, question) for row in queries.itertuples()]
    demo_ids, demo_config = None, {}
    if args.experiment in FEW_SHOT:
        demo_ids, demo_config = add_demonstrations(
            items, queries, args.experiment, args.device
        )
    decide = pipeline(
        "decision",
        model=MODEL,
        revision=REVISION,
        trust_remote_code=True,
        dtype="auto",
        device=args.device,
    )
    # The first request adds FRIDA's special tokens. Freeze the vocabulary
    # lookup afterwards to avoid copying 248k entries for each question.
    encoded = [encode(decide, items[0])]
    decide.tokenizer.get_vocab = cache(decide.tokenizer.get_vocab)
    encoded.extend(encode(decide, item) for item in tqdm(items[1:], desc="Tokenize"))
    order = sorted(range(len(data)), key=lambda i: max(map(len, encoded[i])))
    probabilities = torch.empty(len(data), len(LABELS))
    for start in tqdm(range(0, len(order), args.batch_size), desc="FRIDA"):
        indices = order[start : start + args.batch_size]
        sequences = [s for i in indices for s in encoded[i]]
        batch = score_batch(
            decide.model,
            sequences,
            decide.tokenizer.pad_token_id,
            prefix_cache=args.prefix_cache,
        )
        if start == 0:
            if args.prefix_cache:
                plain = score_batch(
                    decide.model,
                    sequences,
                    decide.tokenizer.pad_token_id,
                    prefix_cache=False,
                )
                print("Cache max |Δp|:", (plain - batch).abs().max().item(), flush=True)
                torch.testing.assert_close(batch, plain, atol=0.02, rtol=0.02)
            ref = decide(items[indices[0]])["sentiment"]["probabilities"]
            expected = torch.tensor([ref[name] for name in LABELS])
            print("Pipeline:", expected, "Batch:", batch[0], flush=True)
            torch.testing.assert_close(batch[0], expected, atol=0.02, rtol=0.02)
        probabilities[indices] = batch

    if not torch.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities")
    result = data[["entity", "label"]].copy()
    result["prediction"] = [
        list(LABELS.values())[i] for i in probabilities.argmax(1).tolist()
    ]
    result[list(LABELS)] = probabilities.numpy()
    if demo_ids is not None:
        result = result.join(demo_ids)
    y, pred = result.label, result.prediction
    metrics = {
        "model": MODEL,
        "revision": REVISION,
        "device": args.device,
        "rows": len(data),
        "f1_pn": f1_score(y, pred, labels=[-1, 1], average="macro", zero_division=0),
        "f1_macro": f1_score(
            y, pred, labels=[-1, 0, 1], average="macro", zero_division=0
        ),
        "labels": [-1, 0, 1],
        "confusion_matrix": confusion_matrix(y, pred, labels=[-1, 0, 1]).tolist(),
    }
    print(json.dumps(metrics, indent=2))
    if args.limit is None:
        directory = (
            "frida_zeroshot" if args.experiment == "e0" else f"frida_{args.experiment}"
        )
        out = Path(__file__).parent / directory
        out.mkdir(exist_ok=True)
        prefix = "" if args.split == "validation" else "train_"
        if args.experiment != "e0":
            config = {
                "experiment": args.experiment,
                "model": MODEL,
                "revision": REVISION,
                "device": args.device,
                "dtype": str(decide.model.dtype),
                "batch_size": args.batch_size,
                "prefix_cache": args.prefix_cache,
                "prefix_alignment": CHUNK_SIZE if args.prefix_cache else None,
                "question": question,
                **demo_config,
            }
            (out / f"{prefix}config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False) + "\n"
            )
        result.to_csv(out / f"{args.split}.tsv", sep="\t", index_label="row_id")
        (out / f"{prefix}metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
