"""FRIDA Decisions V2 zero-shot on a labeled RuSentNE split."""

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
QUESTIONS = {"e0": QUESTION, "e1": QUESTION_E1, "e1b": QUESTION_E1B}
SPLITS = {"train": "train_data.csv", "validation": "validation_data_labeled.csv"}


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


@torch.inference_mode()
def score_batch(model, sequences, pad_id):
    # Batched equivalent of FRIDA's _score_independent for short text.
    # Causal attention ensures right padding cannot affect the last real token.
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    hidden = model.backbone(
        input_ids=ids.to(model.device), use_cache=False
    ).last_hidden_state
    last = torch.tensor([len(s) - 1 for s in sequences], device=model.device)
    rows = torch.arange(len(sequences), device=model.device)
    logits = model.head(hidden[rows, last].float()).reshape(-1, len(LABELS))
    return logits.softmax(-1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=str.lower, choices=QUESTIONS, default="e0")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--batch-size", type=int, default=16)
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
    data = pd.read_csv(
        ROOT / "data/rusentne" / SPLITS[args.split],
        sep="\t",
        nrows=args.limit,
        keep_default_na=False,
    )
    decide = pipeline(
        "decision",
        model=MODEL,
        revision=REVISION,
        trust_remote_code=True,
        dtype="auto",
        device=args.device,
    )
    question = QUESTIONS[args.experiment]
    items = [request(row, question) for row in data.drop(columns="label").itertuples()]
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
        batch = score_batch(decide.model, sequences, decide.tokenizer.pad_token_id)
        if start == 0:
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
                "question": question,
            }
            (out / f"{prefix}config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False) + "\n"
            )
        result.to_csv(out / f"{args.split}.tsv", sep="\t", index_label="row_id")
        (out / f"{prefix}metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
