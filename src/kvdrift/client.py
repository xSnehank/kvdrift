"""Ask questions through any OpenAI-compatible completions endpoint."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from kvdrift.prompts import Question, questions

# Room left in the context window for the answer.
MAX_NEW_TOKENS = {"one": 24, "list": 220}
RESERVE = max(MAX_NEW_TOKENS.values()) + 16


class ServerError(RuntimeError):
    pass


class Client:
    def __init__(self, base_url: str, model: str | None = None, timeout: float = 900):
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.timeout = timeout
        self.model = model or self.models()[0]

    def _call(self, path: str, body: dict | None = None, timeout: float | None = None):
        request = urllib.request.Request(
            self.base_url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise ServerError(f"{path} returned {e.code}: {detail}") from e
        except (OSError, ValueError) as e:
            raise ServerError(f"{path} failed: {e}") from e

    def models(self, timeout: float = 10) -> list[str]:
        return [m["id"] for m in self._call("/v1/models", timeout=timeout)["data"]]

    def version(self) -> str | None:
        try:
            return self._call("/version", timeout=10).get("version")
        except (ServerError, AttributeError):
            return None

    def complete(self, prompt: str, max_tokens: int, logprobs: int | None = None,
                 stop: list[str] | None = None) -> dict:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens,
                "temperature": 0, "seed": 0}
        if logprobs:
            body["logprobs"] = logprobs
        if stop:
            body["stop"] = stop
        return self._call("/v1/completions", body)


class Sizer:
    """Works out how much filler brings a document to a wanted token count."""

    def __init__(self, client: Client, seed: int, shortest: int):
        def tokens(facts: int, filler: int) -> int:
            q = questions(seed=seed, length=0, facts=facts, filler=filler, docs=1,
                          per_doc=1, tasks=("list",))[0]
            return client.complete(q.prompt, 1)["usage"]["prompt_tokens"]

        a, b = (10, 30) if shortest < 4096 else (50, 150)
        ta = tokens(a, 0)
        self.per_fact = (tokens(b, 0) - ta) / (b - a)
        self.per_filler = (tokens(a, 50) - ta) / 50
        self.fixed = ta - a * self.per_fact

    def filler(self, length: int, facts: int) -> int:
        """Filler sentences needed; negative if the facts alone do not fit."""
        # 2% slack: names and numbers vary in token count between documents.
        room = 0.98 * (length - RESERVE) - self.fixed - facts * self.per_fact
        return math.floor(room / self.per_filler)


# Hardest first. Tuning takes the first one where the baseline reaches TUNE_GOAL.
# If none does, the best one still shows a drop as long as it is above TUNE_FLOOR.
FACTS = (1600, 800, 400, 200, 100, 50, 25, 12)
TUNE_GOAL = 0.75
TUNE_FLOOR = 0.4


def tune(client: Client, sizer: Sizer, lengths: list[int], tasks: tuple[str, ...],
         seed: int, concurrency: int, say=lambda text: None):
    """Pick facts per length from the baseline alone.

    Returns {length: facts} and the scores behind it. A length where the model
    stays below TUNE_FLOOR at every setting is left out. The seed differs from the real test, so the
    choice cannot favour particular documents.
    """
    chosen: dict[int, int] = {}
    log = []
    ceiling = FACTS[0]
    for length in lengths:
        best = (TUNE_FLOOR, 0)
        for facts in (f for f in FACTS if f <= ceiling):
            filler = sizer.filler(length, facts)
            if filler < 0:
                continue
            batch = questions(seed=seed + 1_000_003, length=length, facts=facts,
                              filler=filler, docs=4, per_doc=6, tasks=tasks)
            right: dict[str, list[bool]] = {t: [] for t in tasks}
            for doc in range(4):
                for r in ask_document(client, [q for q in batch if q.doc == doc],
                                      concurrency):
                    right[r["task"]] += r["correct"]
                worst = min(sum(v) / len(v) for v in right.values())
                if doc >= 1 and worst < TUNE_FLOOR - 0.05:
                    break  # clearly too hard; do not spend more time on it
            else:
                best = max(best, (worst, facts))
            scores = {t: round(sum(v) / len(v), 3) for t, v in right.items()}
            log.append({"length": length, "facts": facts, "scores": scores})
            say(f"{length} tokens, {facts} facts: "
                + ", ".join(f"{t} {100 * s:.0f}%" for t, s in scores.items()))
            if worst >= TUNE_GOAL:
                chosen[length] = facts
                # A longer document with more facts would only be harder still.
                ceiling = facts
                break
        else:
            if best[1]:
                chosen[length] = best[1]
                say(f"{length} tokens: weak baseline, using {best[1]} facts")
            else:
                say(f"{length} tokens: too hard for this model, leaving it out")
    return chosen, log


def score(question: Question, text: str) -> list[bool]:
    """One bool per requested record."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    if question.task == "one":
        found = re.match(r"[\s:*]*(\d+)", text)
        return [bool(found) and found.group(1) == question.answers[0]]
    text = f"{question.keys[0]} is{text}"
    result = []
    for key, answer in zip(question.keys, question.answers):
        found = re.search(re.escape(key) + r"\s+is[\s:*]*(\d+)", text)
        result.append(bool(found) and found.group(1) == answer)
    return result


def first_token_probability(answer: str, choice: dict) -> float | None:
    """Probability on tokens that start the right answer, where digits begin.

    More sensitive than right or wrong: it moves before answers start to flip.
    """
    lp = choice.get("logprobs") or {}
    if lp.get("top_logprobs"):  # vLLM, SGLang
        steps = list(zip(lp["tokens"], (t or {} for t in lp["top_logprobs"])))
    elif lp.get("content"):  # llama.cpp
        steps = [(c["token"], {t["token"]: t["logprob"] for t in c["top_logprobs"]})
                 for c in lp["content"]]
    else:
        return None
    for token, top in steps:
        if token.strip() == "" and token != "":
            continue
        return min(1.0, sum(math.exp(v) for t, v in top.items()
                            if t.strip() and answer.startswith(t.strip())))
    return 0.0


def ask(client: Client, q: Question) -> dict:
    reply = client.complete(
        q.prompt, MAX_NEW_TOKENS[q.task],
        logprobs=20 if q.task == "one" else None,
        stop=["\n"] if q.task == "one" else ["\n\n", "Question"],
    )
    choice = reply["choices"][0]
    return {
        "id": q.id, "task": q.task, "length": q.length, "doc": q.doc,
        "digest": q.digest, "prompt_tokens": reply["usage"]["prompt_tokens"],
        "expected": list(q.answers), "text": choice["text"],
        "correct": score(q, choice["text"]),
        "p_first": first_token_probability(q.answers[0], choice)
        if q.task == "one" else None,
    }


def ask_document(client: Client, group: list[Question], concurrency: int) -> list[dict]:
    """All questions about one document."""
    # The first question alone fills the prefix cache for the rest.
    first = ask(client, group[0])
    with ThreadPoolExecutor(concurrency) as pool:
        return [first, *pool.map(lambda q: ask(client, q), group[1:])]


def run(client: Client, plan: dict, progress=lambda done, total: None,
        concurrency: int = 4) -> list[dict]:
    """Ask every question in the plan. Any failed request aborts the run."""
    records: list[dict] = []
    total = len(plan["facts"]) * plan["docs"] * plan["per_doc"] * len(plan["tasks"])
    for length_text, facts in plan["facts"].items():
        length = int(length_text)
        batch = questions(
            seed=plan["seed"], length=length, facts=facts,
            filler=plan["filler"][length_text], docs=plan["docs"],
            per_doc=plan["per_doc"], tasks=tuple(plan["tasks"]),
        )
        for doc in range(plan["docs"]):
            records += ask_document(client, [q for q in batch if q.doc == doc], concurrency)
            progress(len(records), total)
        tokens = [r["prompt_tokens"] for r in records if r["length"] == length]
        if not 0.9 * (length - RESERVE) <= min(tokens) <= max(tokens) <= length:
            raise ServerError(
                f"prompts for length {length} were {min(tokens)}-{max(tokens)} "
                "tokens; the server may be truncating them"
            )
    return records
