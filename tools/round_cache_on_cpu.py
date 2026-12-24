"""Predict whether a compressed KV cache will break a model, without a GPU.

    pip install torch transformers
    python tools/round_cache_on_cpu.py Qwen/Qwen2.5-1.5B-Instruct

Runs the Hugging Face model and rounds keys and values the way each format would,
just before they enter the cache. No inference server is involved, so a failure here
is caused by the number format and not by an engine's code. The prompts are short:
passing here does not show that a model copes with long ones.
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from kvdrift.prompts import questions

FP8_MAX = 448.0  # largest number in fp8 (e4m3)


def fp8(x):
    return x.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(x.dtype)


def int8(x):
    return x.round().clamp(-128, 127)


def own_scale(rounding, top):
    """One scale for every token and head, like vLLM's *_per_token_head formats."""

    def apply(x):
        scale = (x.abs().amax(-1, keepdim=True) / top).clamp_min(1e-6)
        return rounding(x / scale) * scale

    return apply


FORMATS = {  # name: (rounding, layers left uncompressed)
    "uncompressed": (lambda x: x, ()),
    "fp8": (fp8, ()),
    "fp8, first layer uncompressed": (fp8, (0,)),
    "fp8_per_token_head": (own_scale(fp8, FP8_MAX), ()),
    "int8_per_token_head": (own_scale(int8, 127.0), ()),
}


class RoundingCache(DynamicCache):
    def __init__(self, rounding, skip, largest):
        super().__init__()
        self.rounding, self.skip, self.largest = rounding, skip, largest

    def update(self, keys, values, layer, *args, **kwargs):
        self.largest[layer] = max(self.largest.get(layer, 0.0), keys.abs().max().item())
        if layer not in self.skip:
            keys, values = self.rounding(keys), self.rounding(values)
        return super().update(keys, values, layer, *args, **kwargs)


@torch.no_grad()
def answer(model, tokenizer, prompt, cache, max_tokens=12):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    text = ""
    for _ in range(max_tokens):
        logits = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        ids = logits[:, -1].argmax(-1, keepdim=True)
        text += tokenizer.decode(ids[0])
    return text


def main():
    name = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    asked = questions(seed=0, length=0, facts=12, filler=20, docs=3, per_doc=2, tasks=("one",))
    largest: dict[int, float] = {}
    for label, (rounding, skip) in FORMATS.items():
        right = sum(
            answer(model, tokenizer, q.prompt, RoundingCache(rounding, skip, largest))
            .strip().startswith(q.answers[0]) for q in asked)
        print(f"{label:32} {right}/{len(asked)} right", flush=True)
    top = sorted(largest.items(), key=lambda item: -item[1])[:3]
    print("largest key values: " + ", ".join(f"layer {i}: {v:.0f}" for i, v in top))


if __name__ == "__main__":
    main()
