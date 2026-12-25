"""Find out how large a first-layer key bias a cache format can take, without a GPU.

    pip install torch transformers
    python tools/scan_key_bias.py int8 316 395 474 632 948
    python tools/scan_key_bias.py fp8 32 64 128 316
    python tools/scan_key_bias.py int4 32 64 128 316

Qwen2.5-1.5B adds up to 316 to the keys of its first layer. This scales that constant
to the sizes given and rounds the cache with one scale per token and head, like
vLLM's *_per_token_head formats. vLLM's int4 also mixes the values of a head with a
Hadamard rotation before rounding, and so does this. The uncompressed model runs at every size as a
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


def hadamard(x):
    """Sign flips and a Walsh-Hadamard transform over the last dimension."""
    d = x.shape[-1]
    h = 1
    while h < d:
        x = x.unflatten(-1, (-1, 2, h))
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack([a + b, a - b], -2).flatten(-3)
        h *= 2
    return x


def int4_rotated(x):
    """int4_per_token_head in vLLM 0.35: rotate, then 16 levels from min to max."""
    d = x.shape[-1]
    signs = torch.randint(0, 2, (d,), generator=torch.Generator().manual_seed(0)) * 2.0 - 1
    y = hadamard(x * signs)
    low, high = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True)
    scale = ((high - low) / 15).clamp_min(1e-6)
    zero = (-low / scale).round().clamp(0, 15)
    y = ((y / scale + zero).round().clamp(0, 15) - zero) * scale
    return hadamard(y) * signs / d


ROUNDING = {"int8": own_scale(int8, 127.0), "fp8": own_scale(fp8, FP8_MAX), "int4": int4_rotated}


def step(name, size):
    """Distance between neighbouring stored values near `size`, the largest in a head."""
    # fp8 stores that largest value as 448, where neighbours are 32 apart. After int4's
    # rotation no stored value corresponds to one original value, so it has no step.
    steps = {"int8": size / 127, "fp8": size * 32 / FP8_MAX}
    return f"step {steps[name]:5.1f}" if name in steps else "rotated   "


class RoundingError:
    """Average rounding error (root mean square) on the keys of the first layer."""

    def __init__(self, rounding):
        self.rounding, self.total, self.count = rounding, 0.0, 0

    def add(self, keys):
        self.total += (self.rounding(keys) - keys).pow(2).sum().item()
        self.count += keys.numel()

    def __str__(self):
        return f"{(self.total / self.count) ** 0.5:.2f}"


class MeasuringCache(RoundingCache):
    def __init__(self, rounding, error):
        super().__init__(rounding, (), {})
        self.error = error

    def update(self, keys, values, layer, *args, **kwargs):
        if layer == 0:
            self.error.add(keys)
        return super().update(keys, values, layer, *args, **kwargs)


@torch.no_grad()
def right(model, tokenizer, asked, rounding, error):
    count = 0
    for q in asked:
        prompt = tokenizer(q.prompt + " ", return_tensors="pt").input_ids
        answer = tokenizer(q.answers[0], add_special_tokens=False, return_tensors="pt").input_ids
        n = answer.shape[1]
        ids = torch.cat([prompt, answer], dim=1)[:, :-1]
        cache = MeasuringCache(rounding, error)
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
        control = right(model, tokenizer, asked, lambda x: x, RoundingError(lambda x: x))
        error = RoundingError(ROUNDING[name])
        rounded = right(model, tokenizer, asked, ROUNDING[name], error)
        print(f"bias {size:5.0f}  {name} {step(name, size)}  key error {error}  "
              f"uncompressed {control}/{len(asked)}  {name} {rounded}/{len(asked)}", flush=True)


if __name__ == "__main__":
    main()
