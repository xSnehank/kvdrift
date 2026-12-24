"""Find out how large a first-layer key bias a cache format can take, without a GPU.

    pip install torch transformers
    python tools/scan_key_bias.py int8 316 395 474 632 948
    python tools/scan_key_bias.py fp8 32 64 128 316

Qwen2.5-1.5B adds up to 316 to the keys of its first layer. This scales that constant
to the sizes given and rounds the cache with one scale per token and head, like
vLLM's *_per_token_head formats. The uncompressed model runs at every size as a
control: if it fails too, that size says nothing about rounding.

Prompts are about 350 tokens. A question counts as right if every digit of the answer
is the model's first choice.
"""

import sys

import torch
from round_cache_on_cpu import FP8_MAX, RoundingCache, fp8, int8, own_scale
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvdrift.prompts import questions

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ROUNDING = {"int8": own_scale(int8, 127.0), "fp8": own_scale(fp8, FP8_MAX)}


def step(name, size):
    """Distance between neighbouring stored values near `size`, the largest in a head."""
    # fp8 stores that largest value as 448, where neighbours are 32 apart.
    return size / 127 if name == "int8" else size * 32 / FP8_MAX


@torch.no_grad()
def right(model, tokenizer, asked, rounding):
    count = 0
    for q in asked:
        prompt = tokenizer(q.prompt + " ", return_tensors="pt").input_ids
        answer = tokenizer(q.answers[0], add_special_tokens=False, return_tensors="pt").input_ids
        n = answer.shape[1]
        ids = torch.cat([prompt, answer], dim=1)[:, :-1]
        cache = RoundingCache(rounding, (), {})
        logits = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=n).logits
        count += bool((logits[0].argmax(-1) == answer[0]).all())
    return count


def main():
    name, sizes = sys.argv[1], [float(x) for x in sys.argv[2:]]
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    bias = model.model.layers[0].self_attn.k_proj.bias
    original = bias.detach().clone()
    large = original.abs() > 30
    asked = questions(seed=0, length=0, facts=12, filler=20, docs=4, per_doc=5, tasks=("one",))
    for size in sizes:
        with torch.no_grad():
            factor = size / original.abs().max()
            bias.copy_(torch.where(large, original * factor, original))
        control = right(model, tokenizer, asked, lambda x: x)
        rounded = right(model, tokenizer, asked, ROUNDING[name])
        print(f"bias {size:5.0f}  {name} step {step(name, size):5.1f}  "
              f"uncompressed {control}/{len(asked)}  {name} {rounded}/{len(asked)}", flush=True)


if __name__ == "__main__":
    main()
