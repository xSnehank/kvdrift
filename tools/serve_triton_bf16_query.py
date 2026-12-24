"""`vllm serve`, except that TRITON_ATTN keeps the query in 16 bits.

With an fp8 KV cache on NVIDIA GPUs, vLLM's Triton attention also converts the
query to fp8, and vLLM 0.35 has no option to stop it. This changes only that, so
the effect of an 8-bit cache can be measured apart from that of an 8-bit query.

    python tools/serve_triton_bf16_query.py serve MODEL --kv-cache-dtype fp8 ...
"""

from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

_original_init = TritonAttentionImpl.__init__


def _init(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    if not getattr(TritonAttentionImpl, "_kvdrift_reported", False):
        TritonAttentionImpl._kvdrift_reported = True
        # Worded so that kvdrift copies this line into its report as proof.
        print("attention backend patched: TRITON_ATTN keeps the query in 16 bits "
              f"(unpatched: {8 if self.supports_quant_query_input else 16})", flush=True)
    self.supports_quant_query_input = False


# At module level on purpose: vLLM's worker processes import this file again.
TritonAttentionImpl.__init__ = _init

if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    main()
