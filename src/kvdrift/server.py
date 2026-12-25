"""Start a server, wait until it answers, and stop only what we started."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from kvdrift.client import Client, ServerError

# Log lines that say which attention code ran. The same flag can take different
# kernels on different GPUs, so a result means little without this.
EVIDENCE = re.compile(
    r"attention backend|kv.?cache.?dtype|store kv cache|xqa|trtllm"
    r"|GPU KV cache size|llama_kv_cache.*(size|own type|n_rot)", re.I)


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None and os.name == "nt":
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)],
                       capture_output=True, check=False)
        process.wait(30)
        return
    # start_new_session made the server a group leader, so this group holds
    # the server and its workers and nothing else.
    for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.5)


@contextmanager
def serve(command: list[str], base_url: str, log: Path, *, model: str | None = None,
          env: dict[str, str] | None = None, startup_timeout: float = 900):
    def answering() -> bool:
        try:
            Client(base_url, model="probe").models(timeout=3)
            return True
        except (ServerError, KeyError, TypeError):
            return False

    if answering():
        raise ServerError(
            f"something already answers at {base_url}; stop it first, "
            "or kvdrift would test the wrong server"
        )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as out:
        try:
            process = subprocess.Popen(
                command, stdout=out, stderr=subprocess.STDOUT,
                env={**os.environ, **(env or {})}, start_new_session=os.name != "nt",
            )
        except OSError as e:
            hint = ("" if os.name != "nt" else
                    " (vLLM needs Linux: run kvdrift inside WSL, not PowerShell)")
            raise ServerError(f"cannot start {command[0]}: {e}{hint}") from e
        try:
            started = time.monotonic()
            deadline = started + startup_timeout
            shown = 0.0
            while not answering():
                if process.poll() is not None:
                    raise ServerError(
                        f"server exited with code {process.returncode}; see {log}\n"
                        + cause(log))
                if time.monotonic() > deadline:
                    raise ServerError(f"server not ready after {startup_timeout:.0f}s; "
                                      f"see {log}\n" + tail(log))
                if time.monotonic() - shown > 15:
                    # Starting can take many minutes; silence looks like a hang.
                    shown = time.monotonic()
                    last = (tail(log, 1) or "no output yet")[-110:]
                    print(f"  still starting, {shown - started:.0f}s: {last}",
                          file=sys.stderr, flush=True)
                time.sleep(1)
            yield Client(base_url, model)
        finally:
            _stop(process)


def tail(log: Path, lines: int = 15) -> str:
    return "\n".join(log.read_text(errors="replace").splitlines()[-lines:])


# vLLM puts "(Worker pid=1) ERROR 12-23 16:06:12 [core.py:1] " before each line.
PREFIX = re.compile(r"^\([^)]*\) (?:[A-Z]+ [0-9-]+ [0-9:]+ \[[^]]*\] ?)?")
EXCEPTION = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception|Interrupt)\b")
NOT_DETAIL = re.compile(r"\s*$|Traceback|\s+File |During handling|The above exception")


def cause(log: Path) -> str:
    """The errors that name a cause, first one first.

    vLLM's processes fail in a chain, so the end of the log only says that
    something else failed.
    """
    lines = [PREFIX.sub("", x) for x in log.read_text(errors="replace").splitlines()]
    seen: dict[str, str] = {}
    for i, line in enumerate(lines):
        if not EXCEPTION.match(line) or "root cause" in line:
            continue
        # Some errors carry their message on the following lines.
        message = [line]
        for extra in lines[i + 1:i + 4]:
            if NOT_DETAIL.match(extra) or EXCEPTION.match(extra):
                break
            message.append(extra)
        seen.setdefault(line, "\n".join(message)[:900])
    return "\n".join(list(seen.values())[:4]) or tail(log)


def evidence(log: Path, limit: int = 12) -> list[str]:
    seen: dict[str, None] = {}
    for line in log.read_text(errors="replace").splitlines():
        if found := EVIDENCE.search(line):
            # vLLM prints its whole config on one line; keep the part that matters.
            start = max(0, found.start() - 80) if len(line) > 240 else 0
            seen.setdefault(line[start:start + 240].strip())
    return list(seen)[:limit]
