"""QLoRA on the text decoder. Score just the three possible next tokens."""
from unsloth import FastModel
import torch
from torch import nn
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from data import MODEL, REV, label_tokens

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
           "out_proj", "gate_proj", "up_proj", "down_proj"]


def load_model():
    path = snapshot_download(MODEL, revision=REV)
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    llm, _ = FastModel.from_pretrained(
        model_name=path, text_only=True, use_exact_model_name=True,
        max_seq_length=512, load_in_4bit=True, dtype=torch.bfloat16,
        use_gradient_checkpointing=False, local_files_only=True)
    if llm.config.model_type != "qwen3_5_text":
        raise RuntimeError(f"Expected the Qwen3.5 text decoder, got {llm.config.model_type}")
    llm.config.use_cache = False
    llm = FastModel.get_peft_model(
        llm, r=32, lora_alpha=64, lora_dropout=0., bias="none",
        target_modules=TARGETS, use_gradient_checkpointing=False, random_state=42)
    llm.print_trainable_parameters()
    return Classifier(llm, label_tokens(tok)), tok


class Classifier(nn.Module):
    def __init__(self, llm, codes):
        super().__init__()
        base = llm.get_base_model()
        head = base.get_output_embeddings()
        if head.weight.shape != (base.config.vocab_size, base.config.hidden_size):
            raise RuntimeError("Need an unquantized output head")
        self.register_buffer("letters", head.weight.detach()[codes].float())
        self.decoder = base.model
        # LoRA is injected into the decoder's linear layers. No LM head or vision weights needed.
        for target in TARGETS:
            if not any(f".{target}.lora_A." in k and p.requires_grad
                       for k, p in self.decoder.named_parameters()):
                raise RuntimeError(f"No trainable adapter on {target}")

    def forward(self, ids, mask):
        states = self.decoder(input_ids=ids, attention_mask=mask, use_cache=False,
                              return_dict=True).last_hidden_state
        with torch.autocast("cuda", enabled=False):
            return states[:, -1].float() @ self.letters.T
