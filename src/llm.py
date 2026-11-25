"""Shared helpers for running an open-weight chat LLM with Hugging Face transformers."""
import re

import torch

from src.device import pick_device, require_gpu_placement


def load_chat_model(name, load_4bit=False):
    """(tokenizer, model) ready for batched generation.

    Left padding makes the generated tokens follow each prompt directly in a batch.
    device_map="auto" spreads the model over the available GPUs; pick_device() rules out
    GPUs this PyTorch build cannot run on. load_4bit stores the weights in 4-bit
    (bitsandbytes NF4), about a quarter of bf16, so a dense 32B model fits ~20 GB.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    device_map = "auto" if pick_device() == "cuda" else "cpu"
    extra = {}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        extra["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                          bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(name, dtype="auto", device_map=device_map, **extra)
    require_gpu_placement(model, name)
    return tok, model


def chat_prompt(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True)


def generate(tok, model, user_texts, max_new_tokens):
    """Greedy (deterministic) replies to a batch of single-turn user messages."""
    enc = tok([chat_prompt(tok, t) for t in user_texts], return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def parse_lines(text, max_n):
    """LLM list output -> up to max_n strings, without list markers or surrounding quotes."""
    items = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        if line:
            items.append(line)
    return items[:max_n]
