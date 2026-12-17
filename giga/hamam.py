"""Full HAMAM for RuSentNE with a bidirectional Giga encoder and PEFT LoRA."""
import csv
import random
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model


HERE = Path(__file__).resolve().parent
MODEL = "ai-sage/Giga-Embeddings-instruct-3B-0826"
REV = "b71168088212f0a13688514e4fc288a86106c4e4"
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class Split:
    def __init__(self, filename, tokenizer):
        with (HERE.parent / "data/rusentne" / filename).open(encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f, delimiter="\t"))
        enc = tokenizer([r["sentence"] for r in self.rows], return_offsets_mapping=True,
                        padding=True, pad_to_multiple_of=8, return_tensors="pt")
        start, end = enc.offset_mapping.unbind(-1)
        a, b = torch.tensor([[int(r[f"entity_pos_{k}_rel"]) for k in ("start", "end")]
                             for r in self.rows]).T
        for i, row in enumerate(self.rows):
            if row["sentence"][int(a[i]):int(b[i])] != row["entity"]:
                raise ValueError(f"{filename}: bad span {i}")
        target = (end > a[:, None]) & (start < b[:, None]) & (end > start)
        if not target.any(1).all() or (target & ~enc.attention_mask.bool()).any():
            raise ValueError("Invalid token alignment")
        self.lengths = enc.attention_mask.sum(1).tolist()
        self.ids, self.attention, self.target = (
            x.cuda() for x in (enc.input_ids, enc.attention_mask, target))
        self.y = torch.tensor([int(r["label"]) + 1 for r in self.rows], device="cuda") if "label" in self.rows[0] else None
        print(filename, len(self.rows), "max tokens", max(self.lengths))

    def batches(self, size, shuffle=False):
        order = list(range(len(self.rows)))
        if shuffle:
            random.shuffle(order)
        order.sort(key=self.lengths.__getitem__)
        batches = [order[i:i+size] for i in range(0, len(order), size)]
        if shuffle:
            random.shuffle(batches)
        return batches

    def batch(self, indices):
        idx = torch.tensor(indices, device="cuda")
        return idx, self.inputs(idx, max(self.lengths[i] for i in indices))

    def inputs(self, idx, length):
        n = (length + 7) // 8 * 8
        return tuple(x[:, :n].index_select(0, idx) for x in (self.ids, self.attention, self.target))


def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True,
                                         padding_side="right")


class Hamam(nn.Module):
    def __init__(self, tok, backend, rank=32):
        super().__init__()
        common = dict(revision=REV, trust_remote_code=True, dtype=torch.bfloat16)
        adapter = dict(r=rank, lora_alpha=2 * rank, target_modules=MODULES, lora_dropout=0.0, bias="none")
        if backend == "unsloth":
            from unsloth import FastSentenceTransformer
            st = FastSentenceTransformer.from_pretrained(
                model_name=MODEL, max_seq_length=192, load_in_4bit=False, load_in_16bit=True,
                use_gradient_checkpointing=False, use_exact_model_name=True, **common)
            st = FastSentenceTransformer.get_peft_model(
                st, random_state=42, use_gradient_checkpointing=False, **adapter)
            # Use contextual token states before sentence-transformers pooling.
            self.encoder = st[0].auto_model
        else:
            base = AutoModel.from_pretrained(MODEL, attn_implementation="sdpa", **common).cuda()
            self.encoder = get_peft_model(base, LoraConfig(**adapter))
        base = self.encoder.get_base_model()
        print("Loaded", type(base).__name__, base.config.model_type)
        if base.config.model_type != "qwen3_bidirec":
            raise RuntimeError("Unexpected backbone")
        if base.config.is_causal or any(block.self_attn.is_causal for block in base.layers):
            raise RuntimeError("Giga must use bidirectional attention")
        if sum(p.numel() for p in self.encoder.parameters() if p.requires_grad) != 61_636_608 * rank // 32:
            raise RuntimeError("Unexpected number of trainable LoRA parameters")
        self.encoder.print_trainable_parameters()
        d = base.config.hidden_size
        self.proj = nn.Linear(d, d, device="cuda")
        self.out = nn.Linear(d, 3, device="cuda")
        self.dropout = nn.Dropout(0.5)
        seed = tok.encode("***", add_special_tokens=False)
        self.mask = nn.Parameter(base.get_input_embeddings().weight.detach()[seed].float().mean(0))

    def forward(self, ids, attention, target, *, return_views=False):
        raw = self.encoder.get_input_embeddings()(ids)
        masked = torch.where(target.unsqueeze(-1), self.mask.to(raw.dtype), raw)
        hidden = self.encoder(inputs_embeds=torch.cat([raw, masked]),
                              attention_mask=attention.repeat(2, 1)).last_hidden_state
        keep = target.repeat(2, 1).unsqueeze(-1)
        mean = (hidden * keep).float().sum(1) / keep.sum(1)
        maximum = hidden.masked_fill(~keep, -torch.inf).amax(1).float()
        h = self.proj(torch.stack([mean, maximum])).tanh()
        if self.training:
            h = self.dropout(h.unsqueeze(0).expand(5, *h.shape)).mean(0)
        # Shared linear head commutes with averaging across the five dropout samples.
        # Axes: pooling (mean/max), input (original/masked), mention, class.
        views = self.out(h).float().reshape(2, 2, ids.shape[0], 3)
        return views if return_views else views.mean((0, 1))
