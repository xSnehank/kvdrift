# Where the 8-bit loss comes from

[The first result](rtx5060-fp8.md) showed that an fp8 KV cache costs Llama-3.2-1B
some accuracy on an RTX 5060. At 64k tokens the loss has at least two parts: **vLLM's
Triton attention also turns the query into 8 bits, and the cache uses one fixed
scale.** Keeping the query in 16 bits removed under half of the loss. Doing that and
giving the cache its own scales removed about three quarters.

## Result

The measure is the average probability the model gives the right first token, over
the same 300 questions about 30 documents of 64,512 tokens. All servers here use
vLLM's Triton attention.

| KV cache | Query | Scale | First-token probability | Drop from bf16 (interval) | Correct |
|---|---|---|---|---|---|
| bf16 | bf16 | | 0.464 | | 70.7% |
| fp8 | fp8 | fixed, 1.0 | 0.336 | 0.128 (0.093 to 0.164) | 60.7% |
| fp8 | bf16 (patched) | fixed, 1.0 | 0.392 | 0.071 (0.052 to 0.091) | 64.7% |
| fp8_per_token_head | bf16 | per token and head | 0.434 | 0.030 (0.012 to 0.048) | 69.7% |

A second bf16 run gave 0.463 and 71.0%. The patched row is compared with that run.

Compared question by question, with the reading of each fixed before the run:

| Change | Difference in first-token probability (interval) |
|---|---|
| Query in 8 bits instead of 16 | 0.057 lower (0.031 to 0.082) |
| One fixed scale instead of a scale per token and head | 0.042 lower (0.016 to 0.068) |
| `fp8_per_token_head` instead of default fp8 (FlashInfer) | 0.034 higher (0.006 to 0.062) |

Intervals hold jointly at 95% within each comparison.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/cause-dark.svg">
  <img src="img/cause-light.svg" width="760" alt="Probability lost on the right answer at 64k tokens: 12.8 points for regular 8-bit, 7.1 with a 16-bit query, 3.0 with self-scaling 8-bit">
</picture>

## In practice

On this GPU, for this model, `--attention-backend TRITON_ATTN --kv-cache-dtype
fp8_per_token_head` kept more of the model's certainty than the default fp8 setup. It
holds about 4% fewer tokens than regular fp8 (179,200 against 186,368) and this run
took 39% longer than regular fp8 with the same attention code.

Keeping the query in 16 bits took 16% longer than regular fp8. These are single runs
on a laptop, so treat the times as rough.

## Limits

- **Do not carry this over to other models.** The setting that does best here,
  `fp8_per_token_head`, [breaks Qwen2.5-1.5B completely](qwen25-fp8.md).
- One small model, one GPU, one synthetic task, one context length.
- The checkpoint has no calibrated scales. With them, the fixed-scale rows may improve.
- The steps between the 8-bit setups are clear in first-token probability only. The
  share of correct answers moves the same way, by 4 to 5 points each, but those
  intervals include zero.
- The scale comparison also changes how vLLM writes and reads the cache, not only the
  scale values.

## Run it

```bash
kvdrift sweep configs/rtx5060-cause.toml -o results/cause
```

```bash
kvdrift sweep configs/rtx5060-query.toml -o results/query
```

The second uses `tools/serve_triton_bf16_query.py`, which starts vLLM 0.35.0 with
`supports_quant_query_input` turned off for Triton attention and changes nothing else.
