"""Controlled versions of LIMIT: attribute count, corpus size, and the position of the asked attribute.

To find out what makes LIMIT difficult, we change one thing at a time.

Attribute count. A relevant document of LIMIT serves about 43 questions, so we cannot shorten it once for all of
them. Thus, we split the questions into groups in which every document answers at most one question, and we build one
shortened corpus per group. A shortened relevant document keeps the asked attribute at a random position among other
attributes sampled from the same document. Every other document keeps its first attributes.

Corpus size. We keep the embeddings fixed and add the other documents in nested random samples (46, 1,000, 5,000,
25,000 and all 50,000 documents).

Position. For every relevant pair we store where the asked attribute stands in its document.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from notlimit.data import read_jsonl, read_relevance
from notlimit.models import Encoder, Side, encode, get_spec, load_encoder
from notlimit.worlds import parse_attributes, render

if TYPE_CHECKING:
    from pathlib import Path

    import numpy.typing as npt

LOADS = (1, 2, 4, 8, 16, 32, 45)
FULL = 45
SIZES = (46, 1000, 5000, 25_000, 50_000)
CUTOFF = 10
TOKENS = 320
POSITIONS = ("first", "early", "middle", "late", "last")


@dataclass(frozen=True, slots=True)
class Limit:
    answer_texts: tuple[str, ...]  # the answer documents, sorted by their id
    other_texts: tuple[str, ...]  # all other documents, sorted by their id
    answer_names: tuple[str, ...]
    other_names: tuple[str, ...]
    answer_attributes: tuple[tuple[str, ...], ...]
    other_attributes: tuple[tuple[str, ...], ...]
    queries: tuple[str, ...]  # the questions with two relevant documents, sorted by their id
    asked: tuple[str, ...]
    relevant: tuple[tuple[int, ...], ...]  # per question: positions of its answers among the answer documents
    panels: tuple[tuple[int, ...], ...]  # groups of questions that share no answer document
    order: tuple[int, ...]  # the fixed random order in which other documents join the corpus


@dataclass(frozen=True, slots=True)
class Pair:
    """One relevant query-document pair at one attribute count."""

    load: int
    place: int  # position of the asked attribute in the document (0 = first; -1 = not parsed)
    hits: tuple[bool, ...]  # in the top ten among 46, 1,000, 5,000, 25,000 and 50,000 documents


def attributes_of(text: str) -> tuple[str, ...]:
    parsed = parse_attributes(text)
    if parsed is None:
        message = f"not an attribute list: {text[:60]!r}"
        raise ValueError(message)
    return parsed


def load_limit(folder: Path) -> Limit:
    import networkx as nx  # noqa: PLC0415

    corpus = {str(document["_id"]): str(document["text"]) for document in read_jsonl(folder / "corpus.jsonl")}
    questions = {str(query["_id"]): str(query["text"]) for query in read_jsonl(folder / "queries.jsonl")}
    relevance = read_relevance(folder)
    answers = sorted({document for documents in relevance.values() for document in documents})
    others = sorted(set(corpus) - set(answers))
    row = {document: index for index, document in enumerate(answers)}
    listed = {document: attributes_of(corpus[document]) for document in answers}
    ids = sorted(query for query in questions if len(relevance.get(query, ())) == 2)  # noqa: PLR2004
    asked = {query: questions[query].split("likes", 1)[-1].strip().rstrip("?").strip() for query in ids}
    usable = [query for query in ids if all(listed[document].count(asked[query]) == 1 for document in relevance[query])]
    # Two questions are joined when they share an answer document; a colouring then gives groups without such a pair.
    # The graph is built over question numbers in a fixed order, so that everybody gets the same groups.
    sharing: dict[str, list[int]] = defaultdict(list)
    for index, query in enumerate(usable):
        for document in relevance[query]:
            sharing[document].append(index)
    conflicts = nx.Graph()
    conflicts.add_nodes_from(range(len(usable)))
    for document in answers:
        conflicts.add_edges_from(itertools.combinations(sharing[document], 2))
    colours = nx.coloring.greedy_color(conflicts, strategy="saturation_largest_first")
    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(usable)):
        grouped[colours[index]].append(index)
    number = {query: index for index, query in enumerate(ids)}
    panels = tuple(tuple(number[usable[index]] for index in group) for _, group in sorted(grouped.items()))
    return Limit(
        tuple(corpus[document] for document in answers),
        tuple(corpus[document] for document in others),
        tuple(corpus[document].split(" likes", 1)[0].strip() for document in answers),
        tuple(corpus[document].split(" likes", 1)[0].strip() for document in others),
        tuple(listed[document] for document in answers),
        tuple(attributes_of(corpus[document]) for document in others),
        tuple(questions[query] for query in ids),
        tuple(asked[query] for query in ids),
        tuple(tuple(row[document] for document in relevance[query]) for query in ids),
        panels,
        tuple(int(index) for index in np.random.default_rng(0).permutation(len(others))),
    )


def shortened_answers(limit: Limit, panel_index: int, load: int) -> tuple[list[str], dict[int, int]]:
    """Texts of the answer documents for one group at `load` attributes, and the position of each asked attribute."""
    wanted = {document: limit.asked[query] for query in limit.panels[panel_index] for document in limit.relevant[query]}
    texts: list[str] = []
    places: dict[int, int] = {}
    for document, attributes in enumerate(limit.answer_attributes):
        if document not in wanted:
            texts.append(render(limit.answer_names[document], attributes[:load]))
            continue
        rng = np.random.default_rng([panel_index, document, load])
        rest = [attribute for attribute in attributes if attribute != wanted[document]]
        kept = [rest[index] for index in sorted(rng.choice(len(rest), load - 1, replace=False))]
        place = int(rng.integers(0, load))
        kept.insert(place, wanted[document])
        places[document] = place
        texts.append(render(limit.answer_names[document], kept))
    return texts, places


def other_texts(limit: Limit, load: int) -> list[str]:
    if load == FULL:
        return list(limit.other_texts)
    return [
        render(name, attributes[:load])
        for name, attributes in zip(limit.other_names, limit.other_attributes, strict=True)
    ]


def hits(
    limit: Limit, answer_scores: npt.NDArray[np.float32], other_scores: npt.NDArray[np.float32], document: int
) -> tuple[bool, ...]:
    """Is one relevant document in the top ten among the answer documents plus growing samples of the others."""
    score = answer_scores[document]
    above = float((answer_scores > score).sum()) + 0.5 * (float((answer_scores == score).sum()) - 1)
    higher, equal = (other_scores > score)[list(limit.order)], (other_scores == score)[list(limit.order)]
    found = [1 + above <= CUTOFF]
    for size in SIZES[1:]:
        added = min(len(limit.order), size - len(limit.answer_texts))
        found.append(1 + above + float(higher[:added].sum()) + 0.5 * float(equal[:added].sum()) <= CUTOFF)
    return tuple(found)


def position_group(place: int, load: int) -> str | None:
    """First, last, or one of three equal thirds of the positions in between."""
    if place < 0 or load < 2:  # noqa: PLR2004
        return None
    relative = place / (load - 1)
    if place == 0:
        return "first"
    if place == load - 1:
        return "last"
    return "early" if relative <= 1 / 3 else "middle" if relative <= 2 / 3 else "late"


@torch.no_grad()
def run_controls(encoder: Encoder, model: torch.nn.Module, limit: Limit, loads: tuple[int, ...] = LOADS) -> list[Pair]:
    """Score every relevant pair at every attribute count."""

    def vectors(texts: list[str], side: Side) -> npt.NDArray[np.float32]:
        return encode(encoder, model, texts, side, TOKENS, 256)

    queries = vectors(list(limit.queries), Side.QUERY)
    pairs: list[Pair] = []
    for load in loads:
        others = vectors(other_texts(limit, load), Side.DOCUMENT)
        groups = (tuple(range(len(limit.queries))),) if load == FULL else limit.panels
        for panel_index, group in enumerate(groups):
            texts, places = list(limit.answer_texts), dict[int, int]()
            if load != FULL:
                texts, places = shortened_answers(limit, panel_index, load)
            answers = vectors(texts, Side.DOCUMENT)
            rows = list(group)
            answer_scores, other_scores = queries[rows] @ answers.T, queries[rows] @ others.T
            for local, query in enumerate(group):
                for document in limit.relevant[query]:
                    if load == FULL:
                        listed = limit.answer_attributes[document]
                        place = listed.index(limit.asked[query]) if limit.asked[query] in listed else -1
                    else:
                        place = places[document]
                    pairs.append(Pair(load, place, hits(limit, answer_scores[local], other_scores[local], document)))
    return pairs


def summarise(pairs: list[Pair]) -> dict[str, dict[str, float]]:
    """Recall@10 by attribute count and corpus size, and by position of the asked attribute at 50,000 documents."""
    table: dict[str, dict[str, float]] = {}
    for load in sorted({pair.load for pair in pairs}):
        at_load = [pair for pair in pairs if pair.load == load]
        row = {
            f"documents_{size}": float(np.mean([pair.hits[index] for pair in at_load]))
            for index, size in enumerate(SIZES)
        }
        for name in POSITIONS:
            grouped = [pair.hits[-1] for pair in at_load if position_group(pair.place, load) == name]
            if grouped:
                row[f"position_{name}"] = float(np.mean(grouped))
        table[f"attributes_{load}"] = row
    return table


def controls(
    model_name: str, data: Path, adapter: Path | None, output: Path, device: str
) -> dict[str, dict[str, float]]:
    encoder = load_encoder(get_spec(model_name), torch.device(device))
    model = encoder.model
    if adapter is not None:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, str(adapter)).eval()
    table = summarise(run_controls(encoder, model, load_limit(data / "limit")))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as out:
        json.dump(table, out, indent=1)
    for load, row in table.items():
        print(load.ljust(14), "  ".join(f"{size:,}: {row[f'documents_{size}']:.3f}" for size in SIZES))
    return table
