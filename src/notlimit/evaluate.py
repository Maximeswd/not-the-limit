"""Evaluation with exact search over all documents: Recall@k on LIMIT-like sets and nDCG@10 on BEIR.

This file has three parts.

(1) The test sets. We report Recall@k over the relevant query-document pairs for LIMIT, its small versions and the
held-out world, and nDCG@10 for the five BEIR collections.

(2) Synonyms. LIMIT-small-synonyms (Weller et al.) replaces every attribute of the 46 documents of LIMIT-small by a
synonym and keeps the questions as written. Some synonyms keep a word of the asked attribute ("Underwater Diving" for
"Scuba Diving"), which a lexical model can still match. Thus, we also report the questions with and without such a
shared word apart. We also provide our own synonyms for 1,067 attributes of LIMIT (`limit_synonyms()`). We wrote this
map ourselves and it was not checked by annotators, so we do not use it for the main results.

(3) The development sets that watch semantic search during training. None of them is a test set of the paper: the
questions are development or training questions of three BEIR collections (NFCorpus dev, SciFact train, FiQA dev),
and we also watch the held-out world with 2,000 relevant documents. FiQA and the world are cut to 10,000 documents,
so these numbers only compare a model with itself.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
from importlib import resources
from typing import TYPE_CHECKING, assert_never

import numpy as np
import torch

from notlimit.data import (
    BEIR_SETS,
    BeirSet,
    ListSet,
    load_beir,
    load_list_set,
    read_jsonl,
    read_questions,
    read_relevance,
)
from notlimit.models import Encoder, Side, encode, get_spec, load_encoder

if TYPE_CHECKING:
    from pathlib import Path

LIST_SETS = {
    "limit": "limit",
    "limit-small": "limit-small",
    "limit-small-synonyms": "limit-small-synonyms",
    "heldout": "worlds/heldout",
    "heldout-2k": "worlds/heldout-2k",
}
LIST_TOKENS, PASSAGE_TOKENS = 320, 512
CUTOFFS = (2, 10, 20, 100)
QUERY_BLOCK = 32
HALF_PRECISION_FROM = 1000
SYNONYM_SET = "limit-small-synonyms"
KEPT = 12  # documents kept per BEIR question: ten, and two spare for ArguAna, whose question is also a document


@dataclass(frozen=True, slots=True)
class Score:
    dataset: str
    measure: str
    value: float
    items: int


def ranks(scores: torch.Tensor, relevant: tuple[int, ...]) -> list[float]:
    """Rank of each relevant document of one query (1 = first); documents with the same score share the middle rank."""
    return [float(1 + (scores > scores[row]).sum() + 0.5 * ((scores == scores[row]).sum() - 1)) for row in relevant]


def recall_at(all_ranks: list[float], cutoff: int) -> float:
    """Share of the relevant query-document pairs ranked at or above the cutoff."""
    return float(np.mean([rank <= cutoff for rank in all_ranks]))


def ndcg_at_10(run: dict[str, dict[str, float]], relevance: dict[str, dict[str, int]]) -> list[float]:
    import pytrec_eval  # noqa: PLC0415

    scored = pytrec_eval.RelevanceEvaluator(relevance, {"ndcg_cut.10"}).evaluate(run)
    return [float(scored[query]["ndcg_cut_10"]) for query in run]


def vectors(encoder: Encoder, model: torch.nn.Module, texts: tuple[str, ...], side: Side, limit: int) -> torch.Tensor:
    return torch.from_numpy(encode(encoder, model, list(texts), side, limit)).to(encoder.device)


def list_set_ranks(encoder: Encoder, model: torch.nn.Module, dataset: ListSet) -> list[list[float]]:
    """Per question: the rank of each of its relevant documents among all documents."""
    documents = vectors(encoder, model, dataset.documents, Side.DOCUMENT, LIST_TOKENS)
    if len(dataset.documents) > HALF_PRECISION_FROM:
        documents = documents.half()  # as in the paper's evaluation of the 50,000-document sets
    queries = vectors(encoder, model, dataset.queries, Side.QUERY, LIST_TOKENS)
    found: list[list[float]] = []
    for begin in range(0, len(dataset.queries), QUERY_BLOCK):
        block = queries[begin : begin + QUERY_BLOCK] @ documents.float().T
        found += [
            ranks(block[local], relevant)
            for local, relevant in enumerate(dataset.relevant[begin : begin + QUERY_BLOCK])
        ]
    return found


def recall_scores(name: str, per_query: list[list[float]], documents: int) -> list[Score]:
    pairs = [rank for query in per_query for rank in query]
    return [
        Score(name, f"recall@{cutoff}", recall_at(pairs, cutoff), len(pairs))
        for cutoff in CUTOFFS
        if cutoff < documents
    ]


def score_list_set(encoder: Encoder, model: torch.nn.Module, data: Path, name: str) -> list[Score]:
    """Recall at every cutoff. LIMIT-small-synonyms is also split by whether the synonym keeps a word."""
    dataset = load_list_set(data / LIST_SETS[name], relevant_first=name == "limit")
    per_query = list_set_ranks(encoder, model, dataset)
    scores = recall_scores(name, per_query, len(dataset.documents))
    if name == SYNONYM_SET and (data / "limit-small" / "corpus.jsonl").exists():
        shared = shared_word_flags(data / "limit-small", data / LIST_SETS[name])
        for label, wanted in (("shared word", True), ("no shared word", False)):
            part = [query for query, flag in zip(per_query, shared, strict=True) if flag is wanted]
            scores += recall_scores(f"{name} ({label})", part, len(dataset.documents))
    return scores


def score_beir(encoder: Encoder, model: torch.nn.Module, name: str, dataset: BeirSet) -> list[Score]:
    documents = vectors(encoder, model, dataset.documents, Side.DOCUMENT, PASSAGE_TOKENS).half()
    queries = vectors(encoder, model, dataset.queries, Side.QUERY, PASSAGE_TOKENS)
    run: dict[str, dict[str, float]] = {}
    for begin in range(0, len(dataset.queries), QUERY_BLOCK):
        block = queries[begin : begin + QUERY_BLOCK] @ documents.float().T
        for local, query in enumerate(dataset.query_ids[begin : begin + QUERY_BLOCK]):
            top = torch.topk(block[local], min(KEPT, len(dataset.documents)))
            kept = zip(top.values.tolist(), top.indices.tolist(), strict=True)
            run[query] = {
                dataset.document_ids[index]: float(value)
                for value, index in kept
                if not (name == "arguana" and dataset.document_ids[index] == query)
            }
    relevance = {
        query: {document: int(grade) for document, grade in grades}
        for query, grades in zip(dataset.query_ids, dataset.relevance, strict=True)
    }
    values = ndcg_at_10(run, relevance)
    return [Score(name, "ndcg@10", float(np.mean(values)), len(values))]


def score_dataset(encoder: Encoder, model: torch.nn.Module, data: Path, name: str) -> list[Score]:
    if name in LIST_SETS:
        return score_list_set(encoder, model, data, name)
    if name in BEIR_SETS:
        return score_beir(encoder, model, name, load_beir(data / "beir" / name))
    known = ", ".join((*LIST_SETS, *BEIR_SETS))
    message = f"unknown evaluation set {name!r}; choose from: {known}"
    raise ValueError(message)


@torch.no_grad()
def evaluate(model_name: str, data: Path, names: tuple[str, ...], adapter: Path | None, device: str) -> list[Score]:
    """Score a base model, or the model with a trained adapter, on the named sets."""
    encoder = load_encoder(get_spec(model_name), torch.device(device))
    model = encoder.model
    if adapter is not None:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, str(adapter)).eval()
    scores: list[Score] = []
    for name in names:
        new = score_dataset(encoder, model, data, name)
        torch.cuda.empty_cache()
        for score in new:
            print(f"{score.dataset:38s} {score.measure:10s} {score.value:.4f}  ({score.items} items)")
        scores += new
    return scores


def save_scores(scores: list[Score], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        json.dump([asdict(score) for score in scores], out, indent=1)


# ---- synonyms

LONG_WORD = 3


def listed_attributes(text: str) -> list[str]:
    """The attributes of a document "Name likes A, B and C.", in order."""
    parts = [part.strip() for part in text.split(" likes ", 1)[1].rstrip(".").split(",")]
    if " and " in parts[-1]:
        before, last = parts[-1].rsplit(" and ", 1)
        parts[-1:] = [before.strip(), last.strip()]
    return parts


def word_stems(text: str) -> frozenset[str]:
    """Lower-case words; a final s is dropped from words longer than three letters."""
    found = re.findall(r"[a-z0-9']+", text.lower())
    return frozenset(word[:-1] if word.endswith("s") and len(word) > LONG_WORD else word for word in found)


def shares_word(attribute: str, synonym: str) -> bool:
    return bool(word_stems(attribute) & word_stems(synonym))


def attribute_synonyms(small: Path, synonym_version: Path) -> dict[str, str]:
    """The synonym of every attribute of LIMIT-small, read from the order of the attributes in the two corpora."""
    originals = [listed_attributes(str(document["text"])) for document in read_jsonl(small / "corpus.jsonl")]
    replaced = [listed_attributes(str(document["text"])) for document in read_jsonl(synonym_version / "corpus.jsonl")]
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    uneven = []
    for before, after in zip(originals, replaced, strict=True):
        if len(before) == len(after):
            for attribute, synonym in zip(before, after, strict=True):
                votes[attribute][synonym] += 1
        else:
            uneven.append((before, after))  # a synonym that holds a comma
    synonyms = {attribute: next(iter(found)) for attribute, found in votes.items() if len(found) == 1}
    for before, after in uneven:  # what is left over once the known synonyms are taken out
        unknown = [attribute for attribute in before if attribute not in synonyms]
        rest = list(after)
        for attribute in before:
            if attribute in synonyms and synonyms[attribute] in rest:
                rest.remove(synonyms[attribute])
        if len(unknown) == 1:
            synonyms.setdefault(unknown[0], ", ".join(rest))
    return synonyms


def shared_word_flags(small: Path, synonym_version: Path) -> tuple[bool, ...]:
    """Per question of LIMIT-small (in file order): does the synonym of its asked attribute keep one of its words?"""
    synonyms = attribute_synonyms(small, synonym_version)
    flags = []
    for query in read_jsonl(small / "queries.jsonl"):
        asked = re.fullmatch(r"Who likes (.*)\?", str(query["text"]))
        if asked is None or asked.group(1) not in synonyms:
            message = f"no synonym found for the question {query['text']!r}"
            raise ValueError(message)
        flags.append(shares_word(asked.group(1), synonyms[asked.group(1)]))
    return tuple(flags)


def limit_synonyms() -> dict[str, str]:
    """Our own synonym for 1,067 attributes of LIMIT (not checked by annotators)."""
    text = resources.files("notlimit").joinpath("assets/limit_synonyms.json").read_text(encoding="utf-8")
    found: dict[str, str] = json.loads(text)
    return found


# ---- development sets and the gate

SEMANTIC = (("nfcorpus", "dev"), ("scifact", "train"), ("fiqa", "dev"))
DEV_DOCUMENTS = 10_000
DEV_TOP = 10
DEV_BATCH = 32


class Measure(Enum):
    NDCG = "ndcg@10"
    RECALL = "recall@10"


@dataclass(frozen=True, slots=True)
class DevSet:
    name: str
    measure: Measure
    max_tokens: int
    document_ids: tuple[str, ...]
    documents: tuple[str, ...]
    queries: tuple[str, ...]
    relevance: tuple[tuple[tuple[str, float], ...], ...]


def cut_corpus(ids: tuple[str, ...], needed: set[str], size: int, seed: int = 0) -> list[int]:
    """Positions of the documents that stay: every needed one, and random others up to `size`."""
    if len(ids) <= size:
        return list(range(len(ids)))
    keep = [index for index, identifier in enumerate(ids) if identifier in needed]
    rest = [index for index, identifier in enumerate(ids) if identifier not in needed]
    extra = np.random.default_rng(seed).choice(len(rest), max(0, size - len(keep)), replace=False)
    return sorted(keep + [rest[index] for index in extra])


def load_dev_sets(data: Path, questions: int | None = None, documents: int = DEV_DOCUMENTS) -> tuple[DevSet, ...]:
    """The three semantic development sets and the held-out world. `questions` and `documents` shrink them for tests."""
    sets: list[DevSet] = []
    for name, split in SEMANTIC:
        full = load_beir(data / "beir" / name, split)
        present = set(full.document_ids)
        rows = [row for row, grades in enumerate(full.relevance) if all(document in present for document, _ in grades)]
        if questions is not None:
            rows = sorted(rows, key=lambda row: len(full.relevance[row]))[:questions]
        needed = {document for row in rows for document, _ in full.relevance[row]}
        kept = cut_corpus(full.document_ids, needed, documents)
        sets.append(
            DevSet(
                f"{name}_{split}",
                Measure.NDCG,
                512,
                tuple(full.document_ids[index] for index in kept),
                tuple(full.documents[index] for index in kept),
                tuple(full.queries[row] for row in rows),
                tuple(full.relevance[row] for row in rows),
            )
        )
    world = data / "worlds" / "heldout-2k"
    relevant = read_relevance(world)
    asked = read_questions(world)[: questions or None]
    corpus = read_jsonl(world / "corpus.jsonl")
    ids = tuple(str(document["_id"]) for document in corpus)
    kept = cut_corpus(ids, {document for query in asked for document in relevant[str(query["_id"])]}, documents)
    sets.append(
        DevSet(
            "heldout-2k",
            Measure.RECALL,
            320,
            tuple(ids[index] for index in kept),
            tuple(str(corpus[index]["text"]) for index in kept),
            tuple(str(query["text"]) for query in asked),
            tuple(tuple((document, 1.0) for document in relevant[str(query["_id"])]) for query in asked),
        )
    )
    return tuple(sets)


def question_value(measure: Measure, grades: dict[str, float], ranked: list[str]) -> float:
    """nDCG@10 (graded, linear gain) or Recall@10 of one question from its ten highest-ranked documents."""
    match measure:
        case Measure.RECALL:
            return sum(document in grades for document in ranked) / len(grades)
        case Measure.NDCG:
            gained = sum(grades.get(document, 0.0) / np.log2(rank + 2) for rank, document in enumerate(ranked))
            ideal = sum(
                grade / np.log2(rank + 2) for rank, grade in enumerate(sorted(grades.values(), reverse=True)[:DEV_TOP])
            )
            return float(gained / ideal)
        case _:
            assert_never(measure)


@torch.no_grad()
def dev_score(encoder: Encoder, model: torch.nn.Module, dev: DevSet) -> float:
    documents = torch.from_numpy(encode(encoder, model, list(dev.documents), Side.DOCUMENT, dev.max_tokens, DEV_BATCH))
    queries = torch.from_numpy(encode(encoder, model, list(dev.queries), Side.QUERY, 64, DEV_BATCH))
    top = torch.topk(queries @ documents.T, DEV_TOP, dim=1).indices.tolist()
    values = [
        question_value(dev.measure, dict(grades), [dev.document_ids[index] for index in ranked])
        for grades, ranked in zip(dev.relevance, top, strict=True)
    ]
    return float(np.mean(values))


def semantic_change(before: dict[str, float], after: dict[str, float]) -> float:
    """Mean nDCG@10 change over the three semantic development sets."""
    names = [f"{name}_{split}" for name, split in SEMANTIC]
    return float(np.mean([after[name] - before[name] for name in names]))
