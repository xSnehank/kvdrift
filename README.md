# kvdrift

[![tests](https://github.com/xSnehank/kvdrift/actions/workflows/tests.yml/badge.svg)](https://github.com/xSnehank/kvdrift/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)

**Does your LLM get worse on long prompts when its KV cache is compressed? Measure it, with error bars.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/formats-dark.svg">
  <img src="docs/img/formats-light.svg" width="760" alt="Qwen2.5-1.5B answers 99.4% of questions correctly uncompressed, 0.6% with fp8, 0.1% with fp8 and its own scales, 98.7% with fp8 except the first layer, and 97% with int8">
</picture>

vLLM, llama.cpp and other servers can store the KV cache in 8 or 4 bits to fit more
tokens in memory. If that costs accuracy, nothing tells you: the server starts and
answers as usual. Sometimes the loss is total, as above. Sometimes it is small and grows
with the prompt, so short tests miss it. vLLM once shipped an 8-bit path that scored
[13% instead of 91%](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html) on a
long-prompt test.

kvdrift asks the same questions of the same model with and without compression, at
several prompt lengths, and tells you whether the difference is real or just noise.

## Try it without a GPU

You need Linux or WSL, Python 3.11+ and `llama-server` from
[llama.cpp](https://github.com/ggml-org/llama.cpp).

```bash
git clone https://github.com/xSnehank/kvdrift && cd kvdrift
```

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -e .
```

```bash
kvdrift sweep configs/demo-cpu.toml -o results/demo
```

This downloads a small model (680 MB) and compares an uncompressed cache with a 4-bit
one. It takes about five minutes on four CPU cores, and finds a serious problem:

```
| task | context | baseline | candidate | drop (interval)         | verdict    |
| ---- | ------- | -------- | --------- | ----------------------- | ---------- |
| list | 1024    | 98.3%    | 1.7%      | +96.7 (+76.4 to +100.0) | REGRESSION |
| one  | 1024    | 100.0%   | 16.7%     | +83.3 (+5.2 to +100.0)  | REGRESSION |
```

(Some columns left out.) The loss depends on the model: Llama-3.2-1B copes far better
with the same setting.

## Test your own server

With servers that are already running, any OpenAI-compatible completions endpoint works:

```bash
kvdrift run --base-url http://127.0.0.1:8000 --label bf16 -o bf16.jsonl
```

```bash
kvdrift run --base-url http://127.0.0.1:8001 --label fp8 --like bf16.jsonl -o fp8.jsonl
```

```bash
kvdrift compare bf16.jsonl fp8.jsonl
```

To have kvdrift start, test and stop each server for you, describe them in a config:

```toml
model = "unsloth/Llama-3.2-1B-Instruct"
lengths = [8192, 32768]

[server]
base_url = "http://127.0.0.1:8000"

[[variant]]            # the first one is the baseline
name = "bf16"
command = ["vllm", "serve", "unsloth/Llama-3.2-1B-Instruct", "--attention-backend", "FLASHINFER"]

[[variant]]
name = "fp8"
command = ["vllm", "serve", "unsloth/Llama-3.2-1B-Instruct", "--attention-backend", "FLASHINFER", "--kv-cache-dtype", "fp8"]
```

Ready-made configs are in [`configs/`](configs). For an RTX 50 laptop on Windows, follow
the [step-by-step setup](docs/rtx50-setup.md).

## Read the verdict

| Verdict | Meaning | Exit code |
|---|---|---|
| `OK` | A drop bigger than your limit (5 points by default) is ruled out | 0 |
| `SMALL LOSS` | A real drop, but smaller than your limit | 0 |
| `REGRESSION` | A real drop, measured above your limit | 1 |
| `INCONCLUSIVE` | Not enough data to say | 2 |
| `NO SIGNAL` | The uncompressed model already fails, so a drop could hide | 2 |

Too little data is never reported as a pass, so the exit code is safe to use in CI.
Errors exit with 3. [How it works](docs/how-it-works.md) covers the test and the
statistics.

## Results so far

| GPU | Model | Engine | Cache | Prompt | Finding |
|---|---|---|---|---|---|
| RTX 5060 Laptop | Qwen2.5-1.5B | vLLM 0.35.0 | fp8, int8 | 2k to 32k | [fp8 breaks it; two settings do not](docs/qwen25-fp8.md) |
| RTX 5060 Laptop | Llama-3.2-1B | vLLM 0.35.0 | fp8 | 8k to 64k | [2.6 points of accuracy lost](docs/rtx5060-fp8.md) (1.1 to 4.2) |
| RTX 5060 Laptop | Llama-3.2-1B | vLLM 0.35.0 | fp8 variants | 64k | [Two avoidable causes](docs/rtx5060-fp8-cause.md) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/length-dark.svg">
  <img src="docs/img/length-light.svg" width="760" alt="Probability lost on the right answer with an 8-bit cache on an RTX 5060: 1.3 points at 8k tokens, 3.2 at 32k and 5.4 at 64k">
</picture>

**Have a different GPU?** One run adds a row.
[Share your result](https://github.com/xSnehank/kvdrift/issues/new?template=gpu-result.yml),
whatever it shows.

## Limits

The test is synthetic: finding facts in long documents. It shows whether the cache still
holds what was written to it, not how good a model is overall. Results apply to the GPU,
engine version and model they were measured on, because the same setting can run
different code elsewhere.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [Apache 2.0](LICENSE).
