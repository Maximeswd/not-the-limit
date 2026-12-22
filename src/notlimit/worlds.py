"""LIMIT-like worlds with a fresh vocabulary: the attributes, the filter against LIMIT, and the generator.

Since all answers of LIMIT come from only 46 documents, a model that is trained on LIMIT itself can simply learn to
favour those documents. Thus, we generate our own worlds. A world has 50,000 documents of 45 attributes ("Name likes
A, B, ... and Z.") and 1,000 questions ("Who likes X?") with two relevant documents each. The person names are
LIMIT's own, permuted per world.

The attributes. We provide 52,000 attributes, namely 1,000 asked attributes for each of 52 worlds; the background
attributes of a world (850) are asked attributes of other worlds. The candidates come from generated lists, Wikipedia
topic lists and Wikidata labels, and we reviewed them before use (`sources()` gives the origin of every attribute).
An attribute is only kept when
    - it has one to four words of letters, at most 40 characters, in Title Case, without " and ";
    - it neither equals nor contains an attribute of LIMIT, up to singular or plural and a leading "the".
With `filter_attributes` you can run the same filter on a list of your own.

The generator. It is seeded, so everybody builds the same worlds. There are two layouts:
    Layout.SEPARATE   every question has its own two relevant documents (2,000 in total). We use it for training,
                      so that no small set of documents holds all answers, and for a second version of the
                      held-out world (`heldout-2k`).
    Layout.LIMIT      the answers come from 46 documents, as in LIMIT. We use it for the held-out world (`heldout`).
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import random
import re
from dataclasses import dataclass
from enum import Enum
from importlib import resources
from typing import TYPE_CHECKING

from notlimit.data import load_vocabulary, read_jsonl

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

SEED = 3030
QUESTIONS = 1000
ATTRIBUTES = 45
DOCUMENTS = 50_000
LIMIT_ANSWER_DOCUMENTS = 46
MIN_LIST = 30
HELD_OUT = 52  # the world on which the paper reports transfer; worlds 50 and 51 are kept out of training as well
FILES = ("corpus.jsonl", "doc_attrs.jsonl", "queries.jsonl", "qrels.jsonl", "incidence.json")


class Layout(Enum):
    SEPARATE = "separate"
    LIMIT = "limit"


@dataclass(frozen=True, slots=True)
class World:
    number: int
    names: tuple[str, ...]  # one per document
    attributes: tuple[tuple[str, ...], ...]  # one list per document, in the order of the text
    answer_positions: tuple[int, ...]  # documents that answer a question
    targets: tuple[str, ...]  # the asked attribute of each question
    pairs: tuple[tuple[int, int], ...]  # per question: its two answer documents, as indices into answer_positions


def render(name: str, attributes: tuple[str, ...] | list[str]) -> str:
    """The text of a document: "Name likes A, B and C."."""
    listed = attributes[0] if len(attributes) == 1 else ", ".join(attributes[:-1]) + f" and {attributes[-1]}"
    return f"{name} likes {listed}."


def parse_attributes(text: str) -> tuple[str, ...] | None:
    """The attribute list of a LIMIT document, or None when the text is not such a list."""
    found = re.search(r"\blikes\b(.*)$", text, flags=re.DOTALL)
    if not found:
        return None
    body = re.sub(r",?\s+and\s+", ", ", found.group(1).strip().rstrip("."))
    attributes = tuple(part.strip() for part in body.split(",") if part.strip())
    return attributes if len(attributes) >= MIN_LIST else None


def limit_names(limit: Path) -> tuple[str, ...]:
    """The person names of LIMIT's documents, sorted."""
    return tuple(
        sorted({str(document["text"]).split(" likes")[0].strip() for document in read_jsonl(limit / "corpus.jsonl")})
    )


def generate(number: int, layout: Layout, names: tuple[str, ...]) -> World:
    """Build world `number` (1 to 52). Each world has its own random streams, so any subset can be built."""
    targets_of, background_of = load_vocabulary()
    background = background_of[f"v{number}"]
    pairs_rng, names_rng, order_rng, background_rng = (
        random.Random(f"{SEED}:{number}:{stream}")  # noqa: S311  (a seeded generator is the point)
        for stream in ("pairs", "names", "order", "background")
    )
    targets = sorted(targets_of[f"v{number}"])[:QUESTIONS]
    pairs_rng.shuffle(targets)
    match layout:
        case Layout.SEPARATE:
            sources = 2 * QUESTIONS
            pairs = [(2 * index, 2 * index + 1) for index in range(QUESTIONS)]
        case Layout.LIMIT:
            sources = LIMIT_ANSWER_DOCUMENTS
            pairs = pairs_rng.sample(list(itertools.combinations(range(sources), 2)), QUESTIONS)
    asked: dict[int, list[str]] = {source: [] for source in range(sources)}
    for target, (first, second) in zip(targets, pairs, strict=True):
        asked[first].append(target)
        asked[second].append(target)
    shuffled = list(names)
    names_rng.shuffle(shuffled)
    answer_positions = sorted(order_rng.sample(range(DOCUMENTS), sources))
    source_at = {position: source for source, position in enumerate(answer_positions)}
    attributes: list[tuple[str, ...]] = []
    for position in range(DOCUMENTS):
        if position in source_at:
            own = list(asked[source_at[position]])
            listed = own + background_rng.sample(background, ATTRIBUTES - len(own))
        else:
            listed = background_rng.sample(background, ATTRIBUTES)
        order_rng.shuffle(listed)
        attributes.append(tuple(listed))
    return World(
        number, tuple(shuffled[:DOCUMENTS]), tuple(attributes), tuple(answer_positions), tuple(targets), tuple(pairs)
    )


def write(world: World, folder: Path) -> None:
    """Write a world in the format of LIMIT, plus the structured attribute lists (doc_attrs.jsonl)."""
    folder.mkdir(parents=True, exist_ok=True)
    k = world.number
    answers = set(world.answer_positions)
    listed: dict[str, list[str]] = {}
    with (folder / "corpus.jsonl").open("w") as corpus, (folder / "doc_attrs.jsonl").open("w") as lists:
        for position, (name, attributes) in enumerate(zip(world.names, world.attributes, strict=True)):
            identifier = f"w{k}_d{position}"
            listed[identifier] = list(attributes)
            row = {"_id": identifier, "title": "", "text": render(name, attributes), "source": position in answers}
            corpus.write(json.dumps(row) + "\n")
            lists.write(json.dumps({"_id": identifier, "attrs": list(attributes)}) + "\n")
    with (folder / "queries.jsonl").open("w") as queries, (folder / "qrels.jsonl").open("w") as relevance:
        for index, (target, pair) in enumerate(zip(world.targets, world.pairs, strict=True)):
            identifier = f"w{k}_q{index}"
            queries.write(json.dumps({"_id": identifier, "text": f"Who likes {target}?", "attr": target}) + "\n")
            for source in pair:
                document = f"w{k}_d{world.answer_positions[source]}"
                relevance.write(json.dumps({"query-id": identifier, "corpus-id": document, "score": 1}) + "\n")
    load = [0] * len(world.answer_positions)
    for first, second in world.pairs:
        load[first] += 1
        load[second] += 1
    incidence = {
        "source_positions": list(world.answer_positions),
        "targets": list(world.targets),
        "pairs": [list(pair) for pair in world.pairs],
        "target_load_per_source": load,
        "doc_attrs_sha": hashlib.sha256(json.dumps(listed, sort_keys=True).encode()).hexdigest(),
    }
    with (folder / "incidence.json").open("w") as out:
        json.dump(incidence, out)


def held_out_targets() -> frozenset[str]:
    """Asked attributes of the worlds that training never asks (50, 51 and the held-out world 52), in lower case."""
    targets_of, _ = load_vocabulary()
    return frozenset(target.lower() for number in (50, 51, HELD_OUT) for target in targets_of[f"v{number}"])


def build(data: Path, train_worlds: int = 40) -> None:
    """Write the training worlds and the two held-out layouts under data/worlds; existing worlds are kept."""
    names = limit_names(data / "limit")
    if len(names) < DOCUMENTS:
        message = f"LIMIT gives {len(names)} person names, {DOCUMENTS} are needed: run `notlimit download` first"
        raise ValueError(message)
    jobs = [
        (number, Layout.SEPARATE, data / "worlds" / "train" / f"v{number}") for number in range(1, train_worlds + 1)
    ]
    jobs += [
        (HELD_OUT, Layout.SEPARATE, data / "worlds" / "heldout-2k"),
        (HELD_OUT, Layout.LIMIT, data / "worlds" / "heldout"),
    ]
    for number, layout, folder in jobs:
        if all((folder / file).exists() for file in FILES):
            continue
        write(generate(number, layout, names), folder)
        print(f"world {number} ({layout.value}): written to {folder}")


# ---- the attributes and the filter against LIMIT

MAX_WORDS, MAX_CHARACTERS = 4, 40
FORM = re.compile(r"[A-Za-z][A-Za-z' \-]*")
SMALL_WORDS = frozenset({"of", "the", "a", "an", "in", "on", "at", "to", "for", "with", "de", "la", "du", "y", "by"})
IRREGULAR = {
    "mouse": "mice",
    "cactus": "cacti",
    "goose": "geese",
    "person": "people",
    "child": "children",
    "tooth": "teeth",
    "foot": "feet",
    "man": "men",
    "woman": "women",
    "fungus": "fungi",
    "octopus": "octopi",
    "ox": "oxen",
    "louse": "lice",
    "die": "dice",
    "moss": "mosses",
    "bus": "buses",
    "glass": "glasses",
}
BOTH_WAYS = IRREGULAR | {plural: singular for singular, plural in IRREGULAR.items()}


class Verdict(Enum):
    KEPT = "kept"
    FORM = "not one to four words of letters"
    CASE = "not in Title Case"
    LIMIT = "equals or contains an attribute of LIMIT"
    DUPLICATE = "occurs twice"


@dataclass(frozen=True, slots=True)
class Judged:
    attribute: str
    verdict: Verdict


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def variants(text: str) -> frozenset[str]:
    """The forms under which two attributes count as the same: singular and plural, with and without "the"."""
    start = normalise(text)
    forms = {start}
    if start.startswith("the "):
        forms.add(start[4:])
    for form in list(forms):
        if form.endswith("ies"):
            forms.add(form[:-3] + "y")
        if form.endswith("es"):
            forms.add(form[:-2])
        if form.endswith("s"):
            forms.add(form[:-1])
        else:
            forms |= {form + "s", form + "es"}
    for form in list(forms):  # irregular plurals and words on -ss, on the last word
        words = form.split()
        last = words[-1] if words else ""
        if last in BOTH_WAYS:
            forms.add(" ".join([*words[:-1], BOTH_WAYS[last]]))
        if last.endswith("ss"):
            forms.add(" ".join([*words[:-1], last + "es"]))
    return frozenset(forms)


def word_sequences(text: str) -> frozenset[str]:
    """Every sequence of adjacent words of a text that is shorter than the text itself."""
    words = normalise(text).split()
    return frozenset(
        " ".join(words[start : start + length])
        for length in range(1, len(words))
        for start in range(len(words) - length + 1)
    )


def has_form(attribute: str) -> bool:
    words = attribute.split()
    return (
        1 <= len(words) <= MAX_WORDS
        and len(attribute) <= MAX_CHARACTERS
        and FORM.fullmatch(attribute) is not None
        and " and " not in f" {attribute.lower()} "
    )


def is_title_case(attribute: str) -> bool:
    return all(
        word[0].isupper() or (place > 0 and word.lower() in SMALL_WORDS)
        for place, word in enumerate(attribute.split())
        if word[0].isalpha()
    )


def limit_attributes(limit: Path) -> frozenset[str]:
    """Every attribute that LIMIT lists in a document or asks for in a question, in all its variants."""
    listed = {
        attribute
        for document in read_jsonl(limit / "corpus.jsonl")
        for attribute in parse_attributes(str(document["text"])) or ()
    }
    asked = {
        str(query["text"]).split("likes", 1)[-1].strip().rstrip("?").strip()
        for query in read_jsonl(limit / "queries.jsonl")
    }
    return frozenset(form for attribute in listed | asked for form in variants(attribute))


def overlaps(attribute: str, keys: frozenset[str]) -> bool:
    """Does the attribute, or a word sequence inside it, equal one of the keys up to their variants?"""
    if variants(attribute) & keys:
        return True
    return any(variants(sequence) & keys for sequence in word_sequences(attribute))


def filter_attributes(candidates: Iterable[str], limit: Path) -> list[Judged]:
    """Judge candidate attributes in their order; the first of two equal candidates is kept."""
    keys = limit_attributes(limit)
    seen: set[str] = set()
    judged = []
    for candidate in candidates:
        attribute = candidate.strip()
        if not has_form(attribute):
            verdict = Verdict.FORM
        elif not is_title_case(attribute):
            verdict = Verdict.CASE
        elif overlaps(attribute, keys):
            verdict = Verdict.LIMIT
        elif variants(attribute) & seen:
            verdict = Verdict.DUPLICATE
        else:
            verdict = Verdict.KEPT
            seen |= variants(attribute)
        judged.append(Judged(attribute, verdict))
    return judged


def sources() -> dict[str, str]:
    """The origin of each attribute: `r1:`/`r2:` generated lists, `wd:` Wikidata, `wp:`/`wps:`/`wpb:` Wikipedia."""
    packed = resources.files("notlimit").joinpath("assets/vocabulary.json.gz").read_bytes()
    found: dict[str, str] = json.loads(gzip.decompress(packed))["sources"]
    return found


def check_vocabulary(limit: Path) -> dict[str, int]:
    """Judge the shipped vocabulary against LIMIT; every one of its 52,000 attributes should be kept."""
    targets, _ = load_vocabulary()
    judged = filter_attributes((attribute for world in targets.values() for attribute in world), limit)
    counts: dict[str, int] = {}
    for item in judged:
        counts[item.verdict.name.lower()] = counts.get(item.verdict.name.lower(), 0) + 1
    return counts
