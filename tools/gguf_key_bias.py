"""Print the largest key bias of every layer in a GGUF model, without running it.

    pip install gguf
    python tools/gguf_key_bias.py model.gguf

Without a file name it looks for the Qwen2.5-0.5B file that llama-server downloaded.
"""

import sys
from pathlib import Path

from gguf import GGUFReader

if len(sys.argv) > 1:
    path = Path(sys.argv[1])
else:
    path = next(Path.home().glob(".cache/**/*qwen2.5-0.5b-instruct-q8_0.gguf"), None)
    if path is None:
        sys.exit("no downloaded model found; give the path of a GGUF file")
print(path.name)
sizes = {int(t.name.split(".")[1]): float(abs(t.data).max())
         for t in GGUFReader(path).tensors if t.name.endswith(".attn_k.bias")}
for layer, size in sorted(sizes.items()):
    print(f"layer {layer:2d}  {size:7.1f}")
