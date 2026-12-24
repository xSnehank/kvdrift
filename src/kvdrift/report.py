"""Compare two result files question by question."""

from __future__ import annotations

import json
from pathlib import Path

from kvdrift import stats


ALL_LENGTHS = 10**9  # sorts after every real length


def save(path: Path, header: dict, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in (header, *records):
            f.write(json.dumps(row) + "\n")


def load(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as f:
        header, *records = (json.loads(line) for line in f if line.strip())
    if header.get("kind") != "kvdrift-run":
        raise ValueError(f"{path} is not a kvdrift result file")
    return header, records


def shared(first: list[dict], second: list[dict]) -> tuple[list[dict], list[dict]]:
    """The questions found in both runs with the very same prompt."""
    common = {(r["id"], r["digest"]) for r in first} & {(r["id"], r["digest"]) for r in second}
    if not common:
        raise ValueError("the two runs have no question in common")
    return ([r for r in first if (r["id"], r["digest"]) in common],
            [r for r in second if (r["id"], r["digest"]) in common])


def compare(baseline: list[dict], candidate: list[dict], *, max_drop: float,
            min_baseline: float, confidence: float, comparisons: int = 1) -> list[dict]:
    """One row per task and length, plus one per task over all lengths.

    `comparisons` is how many candidates share this report. The error rate is
    split over every interval of every candidate, so more rows do not mean more
    false alarms.
    """
    other = {r["id"]: r for r in candidate}
    if set(other) != {r["id"] for r in baseline}:
        raise ValueError("the two runs asked different questions")
    lengths = {r["length"] for r in baseline}
    cells: dict[tuple[str, int], list] = {}
    for a in baseline:
        b = other[a["id"]]
        if a["digest"] != b["digest"]:
            raise ValueError(f"prompt {a['id']} differs between the two runs")
        cells.setdefault((a["task"], a["length"]), []).append((a, b))
        if len(lengths) > 1:
            cells.setdefault((a["task"], ALL_LENGTHS), []).append((a, b))

    def probabilities(pairs):
        return [((a["length"], a["doc"]), a["p_first"], b["p_first"]) for a, b in pairs
                if a["p_first"] is not None and b["p_first"] is not None]

    intervals = len(cells) + sum(bool(probabilities(p)) for p in cells.values())
    alpha = (1.0 - confidence) / (intervals * comparisons)
    rows = []
    for (task, length), pairs in sorted(cells.items()):
        # Document 3 at one length is not document 3 at another.
        drop = stats.paired_drop(
            [((a["length"], a["doc"]), x, y) for a, b in pairs
             for x, y in zip(a["correct"], b["correct"], strict=True)],
            alpha,
        )
        p = probabilities(pairs)
        rows.append({
            "task": task, "length": "all" if length == ALL_LENGTHS else length,
            "n": drop.n, "docs": drop.docs,
            "baseline": drop.baseline, "candidate": drop.candidate,
            "drop": drop.point, "low": drop.low, "high": drop.high,
            "worse": drop.worse, "better": drop.better,
            "same_text": sum(a["text"] == b["text"] for a, b in pairs) / len(pairs),
            "p_baseline": sum(x for _, x, _ in p) / len(p) if p else None,
            "p_candidate": sum(y for _, _, y in p) / len(p) if p else None,
            "p_drop": stats.mean_drop(p, alpha) if p else None,
            "verdict": stats.verdict(drop, max_drop, min_baseline),
        })
    return rows


def exit_code(verdicts: list[str]) -> int:
    if stats.REGRESSION in verdicts:
        return 1
    return 0 if all(v in (stats.OK, stats.SMALL_LOSS) for v in verdicts) else 2


def table(rows: list[dict]) -> str:
    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}%"

    head = ["task", "context", "n", "baseline", "candidate", "drop (interval)",
            "worse/better", "first-token prob", "prob drop (interval)", "verdict"]
    body = [[
        r["task"], str(r["length"]), str(r["n"]), pct(r["baseline"]),
        pct(r["candidate"]),
        f"{100 * r['drop']:+.1f} ({100 * r['low']:+.1f} to {100 * r['high']:+.1f})",
        f"{r['worse']}/{r['better']}",
        "-" if r["p_baseline"] is None
        else f"{r['p_baseline']:.3f} -> {r['p_candidate']:.3f}",
        "-" if r["p_drop"] is None
        else "{:+.3f} ({:+.3f} to {:+.3f})".format(*r["p_drop"]),
        r["verdict"],
    ] for r in rows]
    widths = [max(len(x) for x in col) for col in zip(head, *body)]
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |"
             for row in (head, ["-" * w for w in widths], *body)]
    return "\n".join(lines)
