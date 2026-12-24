# Contributing

**The most useful contribution is a result from your GPU.** Run a config, then
[share the report](https://github.com/xSnehank/kvdrift/issues/new?template=gpu-result.yml),
whatever it shows. No code needed.

To run on another GPU, copy a file from `configs/`, change the model and the server
command, and check it with `--quick` before the long run. Keep these habits:

- Start the uncompressed server twice, so the report shows how much is noise.
- Name the attention backend in every command. Left to choose, vLLM may use
  different code for the compressed and the uncompressed cache.
- Pass `--generation-config vllm` to vLLM. Some models ship with a repetition penalty,
  which punishes them for repeating the digits they are asked to repeat.
- Decide which row you will judge by before you look at the results.

## Code

```bash
pip install -e '.[dev]' && pytest
```

The tests need no GPU and take under a minute. The package itself uses only the
Python standard library; please keep it that way.
