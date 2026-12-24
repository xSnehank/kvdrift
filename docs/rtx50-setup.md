# Run it on an RTX 50 laptop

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

## Before a long run

Close games and other programs that use the GPU. All three servers in this config
have been started on an RTX 5060 laptop GPU (8 GB, driver 621). If one runs
out of memory, lower `--max-model-len` and `lengths` together.

Keep the laptop plugged in and stop Windows from sleeping during the full run.
Each server's answers are saved as soon as it finishes.

## What this GPU can and cannot show

From reading vLLM 0.35:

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
