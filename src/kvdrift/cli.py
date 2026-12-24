"""Command line: `sweep` does everything; `run` and `compare` do it by hand."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

from kvdrift import __version__, report, stats
from kvdrift.client import Client, ServerError, Sizer, run, tune
from kvdrift.prompts import TASKS
from kvdrift.server import evidence, serve

DEFAULTS = {
    "lengths": [8192, 32768], "docs": 20, "per_doc": 10, "tasks": list(TASKS),
    "facts": "auto", "seed": 0, "max_drop": 0.05, "min_baseline": 0.3,
    "confidence": 0.95, "concurrency": 4,
}


def make_plan(client: Client, opt: dict) -> dict:
    if opt["docs"] < 2:
        raise ValueError("docs must be at least 2")
    if unknown := set(opt["tasks"]) - set(TASKS):
        raise ValueError(f"unknown task: {', '.join(sorted(unknown))}")
    lengths = sorted(set(opt["lengths"]))
    tasks = tuple(opt["tasks"])
    sizer = Sizer(client, opt["seed"], lengths[0])
    log = []
    if opt["facts"] == "auto":
        print("  finding a difficulty the uncompressed model can handle",
              file=sys.stderr)
        facts, log = tune(client, sizer, lengths, tasks, opt["seed"], opt["concurrency"],
                          lambda text: print(f"  {text}", file=sys.stderr, flush=True))
        if not facts:
            raise ServerError("this model cannot do the test at any of these lengths, "
                              "even uncompressed; use shorter lengths or a stronger model")
    else:
        facts = dict.fromkeys(lengths, int(opt["facts"]))
    filler = {n: sizer.filler(n, f) for n, f in facts.items()}
    if short := [n for n, f in filler.items() if f < 0]:
        raise ValueError(f"{opt['facts']} facts do not fit in {short[0]} tokens")
    return {
        "seed": opt["seed"], "docs": opt["docs"], "per_doc": opt["per_doc"],
        "tasks": list(tasks), "facts": {str(n): f for n, f in facts.items()},
        "filler": {str(n): f for n, f in filler.items()},
        "too_hard": [n for n in lengths if n not in facts], "tuning": log,
    }


def gpu() -> str | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
         "--format=csv,noheader"], capture_output=True, text=True, check=False)
    return out.stdout.strip() or None


def execute(client: Client, plan: dict, label: str, path: Path, concurrency: int,
            command: list[str] | None = None, log: Path | None = None,
            ) -> tuple[dict, list[dict]]:
    start = time.time()

    def progress(done: int, total: int) -> None:
        print(f"\r  {label}: {done}/{total} questions, {time.time() - start:.0f}s",
              end="", file=sys.stderr, flush=True)

    records = run(client, plan, progress, concurrency)
    print(file=sys.stderr)
    header = {
        "kind": "kvdrift-run", "kvdrift": __version__, "label": label,
        "model": client.model, "engine_version": client.version(), "gpu": gpu(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(start)),
        "seconds": round(time.time() - start, 1), "plan": plan, "command": command,
        # Read after the run: servers log some kernel choices on first use.
        "evidence": evidence(log) if log else [],
    }
    report.save(path, header, records)
    return header, records


def cmd_run(args) -> int:
    client = Client(args.base_url, args.model)
    opt = {k: getattr(args, k) for k in DEFAULTS if hasattr(args, k)}
    plan = report.load(args.like)[0]["plan"] if args.like else make_plan(client, opt)
    execute(client, plan, args.label, args.output, args.concurrency)
    print(f"wrote {args.output}")
    return 0


def cmd_compare(args) -> int:
    head_a, a = report.load(args.baseline)
    head_b, b = report.load(args.candidate)
    if head_a["model"] != head_b["model"]:
        print(f"warning: models differ: {head_a['model']} and {head_b['model']}",
              file=sys.stderr)
    if args.shared:
        a, b = report.shared(a, b)
        print(f"comparing the {len(a)} questions both runs asked", file=sys.stderr)
    rows = report.compare(a, b, max_drop=args.max_drop, confidence=args.confidence,
                          min_baseline=args.min_baseline)
    print(f"{head_a['label']} -> {head_b['label']}\n\n{report.table(rows)}")
    return report.exit_code([r["verdict"] for r in rows])


def cmd_sweep(args) -> int:
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    variants = config.pop("variant", [])
    server = config.pop("server", {})
    model = config.pop("model", None)
    if unknown := set(config) - set(DEFAULTS):
        raise ValueError(f"unknown setting: {', '.join(sorted(unknown))}")
    opt = DEFAULTS | config
    if args.lengths:
        opt["lengths"] = args.lengths
    if args.quick:
        opt |= {"lengths": [min(opt["lengths"])], "docs": 2, "per_doc": 2,
                "facts": 25}
    names = [v["name"] for v in variants]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("need at least two [[variant]] entries with distinct names; "
                         "the first is the baseline")

    out = args.output
    plan, results, failed = None, [], {}
    for v in variants:
        log = out / f"{v['name']}.log"
        print(f"starting {v['name']} (log: {log})", file=sys.stderr)
        try:
            with serve(v["command"], server["base_url"], log, model=model,
                       env=v.get("env"),
                       startup_timeout=server.get("startup_timeout", 900)) as client:
                plan = plan or make_plan(client, opt)
                results.append(execute(
                    client, plan, v["name"], out / f"{v['name']}.jsonl",
                    opt["concurrency"], v["command"], log))
        except ServerError as e:
            if not results:
                raise  # nothing to compare against without the baseline
            # Keep what the other variants already measured.
            failed[v["name"]] = str(e)
            print(f"\n{v['name']} failed: {e}", file=sys.stderr)

    head, base = results[0]
    text = [f"# kvdrift: {head['model']}", "",
            f"Baseline `{names[0]}`. Fails above a {100 * opt['max_drop']:.0f}-point "
            f"drop; intervals hold jointly at {100 * opt['confidence']:.0f}%.",
            f"Engine {head['engine_version'] or 'version unknown'}, "
            f"GPU {head['gpu'] or 'none detected'}, {head['started']}."]
    text += ["Facts per document, chosen from the baseline alone: "
             + ", ".join(f"{f} at {n} tokens" for n, f in plan["facts"].items()) + "."
             if plan["tuning"] else
             f"Facts per document: {next(iter(plan['facts'].values()))}."]
    if plan["too_hard"]:
        text += ["", "Not tested, because the uncompressed model already fails there: "
                 + ", ".join(f"{n} tokens" for n in plan["too_hard"]) + "."]
    summary, verdicts = {}, []
    for h, records in results[1:]:
        rows = report.compare(
            base, records, max_drop=opt["max_drop"], confidence=opt["confidence"],
            min_baseline=opt["min_baseline"], comparisons=len(variants) - 1)
        summary[h["label"]] = rows
        verdicts += [r["verdict"] for r in rows]
        text += ["", f"## {names[0]} -> {h['label']}", "", report.table(rows)]
    for name, error in failed.items():
        text += ["", f"## {name}: FAILED, not tested", "", "```", error, "```"]
    text += ["", "## What the servers said they ran", ""]
    for h, _ in results:
        text += [f"`{h['label']}`: `{' '.join(h['command'])}`", "", "```",
                 *(h["evidence"] or ["(no matching log lines)"]), "```", ""]
    (out / "report.md").write_text("\n".join(text), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(text[: text.index("## What the servers said they ran")]))
    print(f"wrote {out / 'report.md'}")
    if args.quick:
        print("--quick only checks that every server starts and answers. "
              "Verdicts need the full run.")
        return 3 if failed else 0
    if plan["too_hard"]:
        verdicts.append(stats.NO_SIGNAL)
    return 3 if failed else report.exit_code(verdicts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kvdrift", description=__doc__,
        epilog="Exit codes: 0 all OK, 1 regression, 2 not enough evidence, 3 error.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True)

    def gate(p):
        p.add_argument("--max-drop", type=float, default=DEFAULTS["max_drop"])
        p.add_argument("--min-baseline", type=float, default=DEFAULTS["min_baseline"])
        p.add_argument("--confidence", type=float, default=DEFAULTS["confidence"])

    p = sub.add_parser("sweep", help="start each server in a config, test, compare")
    p.add_argument("config", type=Path)
    p.add_argument("-o", "--output", type=Path, default=Path("results"))
    p.add_argument("--lengths", type=int, nargs="+",
                   help="context lengths to test instead of those in the config")
    p.add_argument("--quick", action="store_true",
                   help="only check that every server starts and answers")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("run", help="test one server that is already running")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model")
    p.add_argument("--label", required=True)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--like", type=Path, help="reuse the exact prompts of this result file")
    p.add_argument("--lengths", type=int, nargs="+", default=DEFAULTS["lengths"])
    p.add_argument("--docs", type=int, default=DEFAULTS["docs"])
    p.add_argument("--per-doc", type=int, default=DEFAULTS["per_doc"])
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=DEFAULTS["tasks"])
    p.add_argument("--facts", default=DEFAULTS["facts"],
                   help="facts per document; more is harder (default: auto)")
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--concurrency", type=int, default=DEFAULTS["concurrency"])
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("compare", help="compare two result files")
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--shared", action="store_true",
                   help="use only the questions both runs asked")
    gate(p)
    p.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nkvdrift: cancelled; the server it started has been stopped",
              file=sys.stderr)
        return 130
    except (ServerError, ValueError, KeyError, OSError) as e:
        print(f"kvdrift: {type(e).__name__}: {e}", file=sys.stderr)
        return 3
