# kvdrift

Catches accuracy that an LLM server loses on long prompts when it compresses
its KV cache.

Servers such as vLLM and llama.cpp can store the KV cache in 8 or 4 bits to
save memory. The damage, when there is any, tends to grow with context length, and
short tests do not see it. vLLM once shipped an 8-bit path that scored 13%
instead of 91% on a 128k-token retrieval test
([their write-up](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html)).

kvdrift asks the same questions of the same model with and without compression,
at several context lengths, and says whether the difference is real.

## Use it

Needs Python 3.11 or newer and nothing else. It talks to any server with an
OpenAI-compatible completions endpoint.

```bash
git clone https://github.com/xSnehank/kvdrift && cd kvdrift && pip install -e .
```

```bash
kvdrift sweep configs/rtx5060.toml -o results/rtx5060
```

`sweep` starts each server in the config, tests it, stops it, and writes
`report.md`, `report.json`, one `.jsonl` per variant with every answer, and the
server logs. The first variant is the baseline.

If a server is already running, use `run` and `compare`:

```bash
kvdrift run --base-url http://127.0.0.1:8000 --label bf16 -o bf16.jsonl
```

```bash
kvdrift run --base-url http://127.0.0.1:8000 --label fp8 --like bf16.jsonl -o fp8.jsonl
```

```bash
kvdrift compare bf16.jsonl fp8.jsonl
```

## Findings

On an RTX 5060, vLLM's 8-bit cache cost a small model 2.6 points of accuracy
(interval 1.1 to 4.2). Details and limits: [docs/rtx5060-fp8.md](docs/rtx5060-fp8.md).
Part of the loss comes from an 8-bit query and part from a fixed scale:
[docs/rtx5060-fp8-cause.md](docs/rtx5060-fp8-cause.md).

## Read the result

| Verdict | Meaning | Exit code |
|---|---|---|
| `OK` | The data rules out a drop bigger than `max_drop` (5 points by default) | 0 |
| `SMALL LOSS` | A real drop, but the data rules out one bigger than `max_drop` | 0 |
| `REGRESSION` | A real drop, and the measured size is above `max_drop` | 1 |
| `INCONCLUSIVE` | Too little data to say. Raise `docs` | 2 |
| `NO SIGNAL` | The uncompressed model already fails the task, so a drop could hide. Use fewer `facts`, shorter `lengths` or a stronger model | 2 |

An error exits with 3. If one variant fails to start, the others are still
reported.

The `one` task asks for one record, `list` for five in a row. Later items in
`list` are looked up while generating, so they exercise the decode kernel,
which is often different code from the prefill kernel.

Each document is a list of facts such as "The magic number for amber-falcon is
4821973", padded with filler to the wanted length. More facts make the task
harder. By default (`facts = "auto"`) kvdrift first tries the uncompressed server
on separate documents and takes the largest number of facts at which it still
scores 75%. If it never gets there, kvdrift uses its best setting, as long as that
is above 40%. Otherwise it leaves the length out, and the report says so.
The compressed servers play no part in that choice.

"First-token prob" is the average probability the model put on the right first
token. It usually moves before answers start to flip. An interval that stays above
zero means the compressed cache really is less sure of itself, even if the answers
still come out right.

With several lengths, the `all` rows pool them. Decide before a run which row you
will judge by: picking the most striking row afterwards finds effects in noise.

## On an RTX 5060 laptop

vLLM does not run on Windows directly, so everything below happens in WSL2
(Ubuntu), not in PowerShell. Keep about 30 GB of disk free.

1. In PowerShell as administrator, install Ubuntu. Restart if it asks, then
   open "Ubuntu" from the Start menu and pick a username and password.

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. In the Ubuntu window, get this project.

   ```bash
   git clone https://github.com/xSnehank/kvdrift ~/kvdrift && cd ~/kvdrift
   ```

3. Install the C compiler that vLLM uses at startup. A fresh Ubuntu has none.

   ```bash
   sudo apt update && sudo apt install -y build-essential
   ```

   Then install vLLM and kvdrift. The script checks the compiler, GPU, driver
   and disk first, and is safe to run again if it stops.

   ```bash
   bash setup-wsl.sh
   ```

4. Switch to the new environment. Do this in every new Ubuntu window.

   ```bash
   source ~/kvdrift-env/bin/activate
   ```

5. Check that every server starts, before the long run.

   ```bash
   kvdrift sweep configs/rtx5060.toml -o results/quick --quick
   ```

6. Run the real test.

   ```bash
   kvdrift sweep configs/rtx5060.toml -o results/rtx5060
   ```

Close games and other programs that use the GPU first. All three servers in this
config have been started on an RTX 5060 laptop GPU (8 GB, driver 621). If one runs
out of memory, lower `--max-model-len` and `lengths` together.

Keep the laptop plugged in and stop Windows from sleeping during the full run.
Each server's answers are saved as soon as it finishes.

What this GPU can and cannot show, from reading vLLM 0.35:

- It reads an 8-bit cache by converting it back to 16 bits, with the query kept
  in 16 bits. H100-class GPUs can also compute in 8 bits directly. The losses
  reported on those GPUs ([example](https://arxiv.org/abs/2611.30027)) come
  partly from that path, so **an `OK` here says nothing about an H100**.
- It does cover the consumer Blackwell path, which has its own kernels.
- vLLM uses a scale of 1.0 for the compressed cache unless the checkpoint
  carries calibrated scales. This config uses an uncalibrated checkpoint.

The report lists the log lines that say which attention code ran. Check them
before drawing conclusions: the same flag means different kernels on different
GPUs.

## How the statistics work

- Both variants get byte-identical prompts, checked by hash, and answers are
  compared pair by pair.
- Questions about the same document are not independent. The interval is the
  wider of a t interval over documents and an exact interval over questions.
- The error rate is split across every row in the report, so adding lengths or
  variants does not add false alarms.
- Run the baseline twice, as the configs do. If the second copy is not `OK`,
  do not trust the other rows.
- In simulation, with 6 rows and 20 documents of 10 answers, a 25% flip rate is
  flagged almost every time, an 8% rate is mostly `INCONCLUSIVE`, and a 3% rate
  is never flagged. With 50 answers per document, 8% is flagged 85% of the time
  and 3% passes 90% of the time. Raising `per_doc` is cheap, because the server
  caches each document; raising `docs` costs more but adds independent evidence.

Limits: the task is synthetic retrieval. It is a sensitive probe of whether the
cache still holds what was written, not a measure of overall model quality.

## Develop

```bash
pip install -e '.[dev]' && pytest
```

`configs/llamacpp-cpu.toml` runs the whole thing against a real engine without
a GPU.

## License

[Apache License 2.0](LICENSE)
