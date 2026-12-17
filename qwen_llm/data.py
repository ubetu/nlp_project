"""RuSentNE mention-level prompts for the Qwen3.5 chat template."""
import csv
import random
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-9B"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
LABELS = ("A", "B", "C")
PROMPT = """Classify sentiment toward only the marked mention in Russian news.
Include reported opinions. A negative event alone does not imply blame.
A = negative, B = neutral, C = positive. Reply with one letter.
"""


def render(row):
    text = row["sentence"]
    a, b = int(row["entity_pos_start_rel"]), int(row["entity_pos_end_rel"])
    if text[a:b] != row["entity"]:
        raise ValueError("Bad entity offset")
    tag = row["entity_tag"]
    return f"{PROMPT}{text[:a]}<{tag}>{text[a:b]}</{tag}>{text[b:]}"


def label_tokens(tok):
    codes = [tok.encode(s, add_special_tokens=False) for s in LABELS]
    if any(len(c) != 1 for c in codes) or len({c[0] for c in codes}) != 3:
        raise ValueError(f"Expected three distinct single-token labels, got {codes}")
    return [c[0] for c in codes]


class Split:
    def __init__(self, filename, tok):
        with (HERE.parent / "data/rusentne" / filename).open(encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f, delimiter="\t"))
        template = tok.apply_chat_template([{"role": "user", "content": "BODY_HERE"}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
        left, right = template.split("BODY_HERE")
        prompts = [left + render(r) + right for r in self.rows]
        encoded = tok(prompts, padding=True, pad_to_multiple_of=8, add_special_tokens=False, return_tensors="pt")
        self.ids = encoded.input_ids.cuda()
        self.attn = encoded.attention_mask.cuda()
        self.length = encoded.attention_mask.sum(1).tolist()
        if self.ids.shape[1] > 512 or not self.attn[:, -1].all():
            raise ValueError("Expected left-padded prompts within 512 tokens")
        self.gold = None
        if "label" in self.rows[0]:
            self.gold = torch.tensor([int(r["label"])+1 for r in self.rows], device="cuda")
        print(filename, len(self.rows), "max tokens", max(self.length), flush=True)

    def batches(self, n, shuffle=False):
        ids = list(range(len(self.rows)))
        if shuffle:
            random.shuffle(ids)
        ids.sort(key=self.length.__getitem__)
        batches = [ids[i:i+n] for i in range(0, len(ids), n)]
        if shuffle:
            random.shuffle(batches)
        return batches

    def batch(self, rows):
        n = (max(self.length[i] for i in rows) + 7) // 8 * 8
        idx = torch.tensor(rows, device="cuda")
        return idx, self.ids[:, -n:].index_select(0, idx), self.attn[:, -n:].index_select(0, idx)
