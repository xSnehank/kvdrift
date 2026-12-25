# An fp8 KV cache breaks Qwen2.5-1.5B

**With vLLM 0.35.0's fp8 KV cache, Qwen2.5-1.5B-Instruct went from 99.4% right to
0.6%, on prompts as short as 2,000 tokens.** The server starts, answers and reports no
error. Leaving only the first layer uncompressed restored 98.7%.

## Result

RTX 5060 Laptop GPU, vLLM's Triton attention, 25 documents for each of three prompt
lengths, 900 questions per row, 24 December 2026.

| KV cache | 2,048 tokens | 8,192 | 32,768 | All | Drop in points (interval) | Verdict |
|---|---|---|---|---|---|---|
| bf16 | 100.0% | 99.7% | 98.7% | 99.4% | | |
| bf16, started again | 100.0% | 99.7% | 98.7% | 99.4% | 0.0 (-0.9 to 0.9) | `OK` |
| fp8 | 0.3% | 1.3% | 0.0% | **0.6%** | 98.9 (96.2 to 100.0) | `REGRESSION` |
| fp8, query kept in bf16 | 0.3% | 2.3% | 0.0% | **0.9%** | 98.6 (95.7 to 99.9) | `REGRESSION` |
| fp8_per_token_head | 0.0% | 0.0% | 0.3% | **0.1%** | 99.3 (96.9 to 100.0) | `REGRESSION` |
| fp8, first layer in bf16 | 99.7% | 99.0% | 97.3% | **98.7%** | 0.8 (-1.2 to 2.7) | `OK` |
| int8_per_token_head | 96.0% | 98.3% | 96.7% | **97.0%** | 2.4 (-0.2 to 5.1) | `INCONCLUSIVE` |

The verdict asks whether a drop of more than 5 points is ruled out. Intervals hold
jointly at 95% within each comparison.

## What to do

For this model, add `--kv-cache-dtype-skip-layers 0`:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers 0
```

It keeps 27 of 28 layers compressed, so by calculation the cache holds about 3% fewer
tokens than with every layer in fp8. The fix is not new: others have reported it for
Qwen2.5 models. This measures it next to the alternatives.

int8_per_token_head also avoids the collapse, but answered 24 questions wrong that bf16
got right, against 2 the other way. The limit of 5 points falls just inside its interval.

## Why it happens

The first layer adds a large constant, a bias, to its keys: up to 316 in this model,
against 102 in the next-highest layer. fp8 has few digits, so it rounds numbers that
large in steps of 32, and the error drowns the small differences that attention depends
on. A scale per head does not help fp8, because the large and small numbers sit in the
same head. int8 spreads its steps evenly, about 2.5 apart here, which is fine enough.

Llama-3.2-1B has no such bias, which fits the much smaller loss
[measured there](rtx5060-fp8.md).

The same failure and the same two ways out appear on a CPU without vLLM:

```bash
python tools/round_cache_on_cpu.py Qwen/Qwen2.5-1.5B-Instruct
```

| Format, 6 questions of about 350 tokens | Right |
|---|---|
| uncompressed | 6 |
| fp8 | 0 |
| fp8, first layer uncompressed | 6 |
| fp8_per_token_head | 0 |
| int8_per_token_head | 6 |

## How large a bias is too large

int8 is not immune, it only takes more. Here the first-layer bias is scaled to other
sizes and the cache is rounded on a CPU, the way vLLM's `per_token_head` formats do it.
Each cell is 20 questions of about 350 tokens. The uncompressed model answered 20 of 20
every time. The model as released has a bias of 316.

| Bias | int8 right | | Bias | fp8 right | int4 right |
|---|---|---|---|---|---|
| 316 | 20 | | 32 | 20 | 20 |
| 395 | 18 | | 64 | 14 | 13 |
| 474 | 19 | | 128 | 10 | 0 |
| 632 | 5 | | 316 | 0 | 0 |
| 948 | 0 | | | | |

So int8 copes with a bias roughly ten times larger than fp8 or int4 does. A startup
warning needs a different limit for int8.

The width of the steps a format can store near the bias explains most of this, as
[SRKRZ23 worked out](https://github.com/vllm-project/vllm/pull/63081#issuecomment-8041532810)
on the pull request. For int8 and fp8 the failures begin when the steps are about 4 to 5
wide. Two details do not fit a single rule for every format:

- vLLM's int4 mixes the values of a head before rounding (a Hadamard rotation), so its
  steps do not map to the original values.
- The average rounding error on the keys lines up int8 and int4, which both begin to
  fail near 1. fp8 already fails at 0.3, because its error sits on the few large values.

A CPU simulation of one altered model is a guide, not a measurement of vLLM.

```bash
python tools/scan_key_bias.py int8 316 395 474 632 948
```

```bash
python tools/scan_key_bias.py fp8 32 64 128 316
```

```bash
python tools/scan_key_bias.py int4 32 64 128 316
```

## Limits

- One model of the family, one GPU, one synthetic task.
- Only Triton attention was measured. The CPU check suggests that the format is at
  fault and not the kernel, but vLLM's other attention backends were not run here.
- The checkpoint has no calibrated scales. vLLM says at startup that accuracy may drop
  without them.
- The plan was changed after a first check with 4 questions: shorter prompts and the
  two ways out were added. The readings were fixed before the full run, and are in
  `configs/rtx5060-qwen.toml`.

## Run it

```bash
kvdrift sweep configs/rtx5060-qwen.toml -o results/qwen
```
