"""Deterministic retrieval prompts of a chosen length.

A document is many near-identical records ("The magic number for X is N."),
so answering means attending to one exact place in the KV cache. Two tasks:

* one:  ask for one record. The answer depends mostly on the prefill path.
* list: ask for several records. Later answers are looked up while
  generating, so they depend on the decode path, which engines often run
  through a different kernel.

More facts make the task harder; filler sentences set the length.

Questions sit after the document, so a server with prefix caching processes
each document once and reads the cached, compressed KV for every question.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

ADJECTIVES = """amber ancient arctic autumn bitter blazing bold brave bright
brisk broken bronze calm careful clever cloudy coastal copper cosmic crimson
crisp curious daring dusty eager early earnest eastern electric emerald empty
faded fancy fearless fierce floral foggy forest frosty gentle giant gilded
glossy golden graceful grand hidden hollow humble icy idle indigo iron ivory
jagged jolly keen lively lonely lucky lunar mellow mighty misty modern mossy
narrow nimble noble northern olive orange pale patient playful polite proud
purple quiet rapid restless rocky royal rustic sandy scarlet secret shiny
silent silver sleepy smoky solar southern steady stormy sturdy subtle sunny
swift tender timid tiny velvet violet vivid wandering western wild windy
wooden young""".split()

NOUNS = """acorn anchor antler apple arrow badger barrel basket beacon beetle
bell bison blanket bottle bridge bucket butterfly button camel candle canyon
castle cedar cherry circle cliff clover comet compass coral cricket crystal
desert dolphin dragon eagle engine falcon feather fern fiddle flute fossil
fountain garden glacier goose hammer harbor hawk helmet heron island jacket
jaguar kettle ladder lagoon lantern lemon lizard lobster magnet maple marble
meadow mirror monkey mountain needle oak ocean orchid otter owl paddle panther
parrot pebble pelican penguin pepper pillow pine planet pony puzzle rabbit
raven ribbon river robin rocket saddle sailor salmon shadow shell sparrow
spider statue summit temple thunder tiger tower trumpet tulip tunnel turtle
valley violin walnut willow window wizard wolf zebra""".split()

FILLER = (
    "The grass is green.", "The sky is blue.", "The sun is yellow.",
    "Here we go.", "There and back again.",
)

INTRO = (
    "Below is a list of facts. Each magic number belongs to exactly one name. "
    "Remember them, because questions follow.\n\n"
)

TASKS = ("one", "list")


@dataclass(frozen=True)
class Question:
    id: str
    task: str
    length: int
    doc: int
    prompt: str
    keys: tuple[str, ...]
    answers: tuple[str, ...]

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.prompt.encode()).hexdigest()[:16]


def _document(rng: random.Random, facts: int, filler: int):
    keys = [f"{a}-{n}" for a in ADJECTIVES for n in NOUNS]
    if not 5 <= facts <= len(keys):
        raise ValueError(f"facts must be between 5 and {len(keys)}")
    rng.shuffle(keys)
    records = [(k, str(rng.randint(1_000_000, 9_999_999))) for k in keys[:facts]]
    body = [f"The magic number for {k} is {v}." for k, v in records]
    body += [FILLER[i % len(FILLER)] for i in range(filler)]
    rng.shuffle(body)
    return INTRO + "\n".join(body) + "\n\n", records


def questions(
    *, seed: int, length: int, facts: int, filler: int, docs: int, per_doc: int,
    tasks: tuple[str, ...], list_size: int = 5,
) -> list[Question]:
    """All questions for one context length. Same arguments, same prompts."""
    out = []
    for doc in range(docs):
        rng = random.Random(f"{seed}:{length}:{doc}")
        text, records = _document(rng, facts, filler)
        for task in tasks:
            size = 1 if task == "one" else list_size
            deck: list[tuple[str, str]] = []
            for i in range(per_doc):
                # Deal from a shuffled deck, so no fact is asked again before
                # all others were: repeats add questions but no information.
                if len(deck) < size:
                    deck = rng.sample(records, len(records))
                picked, deck = deck[:size], deck[size:]
                keys = tuple(k for k, _ in picked)
                if task == "one":
                    ask = (
                        f"Question: What is the magic number for {keys[0]}?\n"
                        f"Answer: The magic number for {keys[0]} is"
                    )
                else:
                    ask = (
                        "Question: What are the magic numbers for "
                        f"{', '.join(keys)}? List them in that order.\n"
                        f"Answer:\nThe magic number for {keys[0]} is"
                    )
                out.append(Question(
                    id=f"{task}/{length}/{doc}/{i}", task=task, length=length,
                    doc=doc, prompt=text + ask, keys=keys,
                    answers=tuple(v for _, v in picked),
                ))
    return out
