#!/usr/bin/env bash
# Installs vLLM and kvdrift in ~/kvdrift-env. Run inside WSL (Ubuntu):
#   bash setup-wsl.sh
# Safe to run again; it continues where it stopped.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
env="$HOME/kvdrift-env"
stop() { echo "STOP: $*" >&2; exit 1; }

[ "$(uname -s)" = Linux ] || stop "run this inside WSL (Ubuntu), not in Windows."
command -v curl >/dev/null || stop "curl is missing. Run: sudo apt update && sudo apt install -y curl"
command -v gcc >/dev/null || stop "the C compiler that vLLM needs is missing. Run: sudo apt update && sudo apt install -y build-essential"
export PATH="$PATH:/usr/lib/wsl/lib"
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)" || true
[ -n "$driver" ] || stop "the GPU is not visible here. In PowerShell run 'wsl --update' and then 'wsl --shutdown', and open Ubuntu again."
[ "${driver%%.*}" -ge 580 ] || stop "driver $driver is too old; vLLM needs 580 or newer."
free_gb="$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9)"
[ "$free_gb" -ge 30 ] || [ -x "$env/bin/vllm" ] || stop "only $free_gb GB free; this needs about 30 GB."
echo "GPU found, driver $driver, $free_gb GB free."

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x "$env/bin/python" ] || uv venv --python 3.12 "$env"
# shellcheck disable=SC1091
source "$env/bin/activate"

echo "Installing vLLM. This downloads several GB."
# No --torch-backend here: the cu130 index lacks a torchaudio that vLLM 0.35.0
# pins, and the default PyPI torch is already built for CUDA 13.0.
UV_HTTP_TIMEOUT=600 uv pip install "vllm==0.35.0"
# Ready-made GPU kernels. RTX 50 cards (12.0) need one small package; without
# --sm this fetches kernels for every GPU type. That mode calls pip itself.
uv pip install pip
if [ "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)" = "12.0" ]; then
  flashinfer download-kernels --sm sm120f
else
  vllm download-kernels
fi
uv pip install -e "$here"

python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
major, minor = torch.cuda.get_device_capability()
print(f"PyTorch {torch.__version__} sees {torch.cuda.get_device_name()} (sm{major}{minor})")
# vLLM compiles GPU code when it starts. Try that now, not after a long wait.
x = torch.arange(1000.0, device="cuda")
assert torch.equal(torch.compile(lambda v: v * 2 + 1)(x), x * 2 + 1)
print("Compiling GPU code works")
PY
echo
echo "Ready. In every new Ubuntu window, first run:"
echo "  source ~/kvdrift-env/bin/activate && cd \"$here\""
