"""The datasets we use, where they are stored, and how we read them.

We do so by pulling from publicly available datasets. Everything lives under one data folder:

    limit/, limit-small/, limit-small-synonyms/   LIMIT and its two small versions (Weller et al.)
    msmarco/triplets.parquet                      MS MARCO triplets with BM25 negatives
    beir/<name>/                                  the five BEIR collections of the paper
    worlds/train/v<k>/, worlds/heldout-*/         our generated LIMIT-like worlds (see worlds.py)
"""

from __future__ import annotations

import csv
import gzip
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

LIMIT_SETS = {
    "limit": "orionweller/LIMIT",
    "limit-small": "orionweller/LIMIT-small",
    "limit-small-synonyms": "orionweller/LIMIT-small-synonyms",
}
BEIR_SETS = ("nfcorpus", "scifact", "arguana", "scidocs", "fiqa")
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
MARCO_REPO = "sentence-transformers/msmarco-bm25"
MARCO_FILE = "triplet/train-00000-of-00001.parquet"
QUESTION = "Who likes "
SAMPLED_QUERIES = 1000


@dataclass(frozen=True, slots=True)
class ListSet:
    """A LIMIT-like set: documents, questions, and for each question the positions of its relevant documents."""

    documents: tuple[str, ...]
    queries: tuple[str, ...]
    relevant: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class BeirSet:
    document_ids: tuple[str, ...]
    documents: tuple[str, ...]
    query_ids: tuple[str, ...]
    queries: tuple[str, ...]
    relevance: tuple[tuple[tuple[str, float], ...], ...]  # per query: (document id, grade)


def read_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def asked_attribute(query: dict[str, object]) -> str:
    """The attribute a question asks for, in lower case."""
    stored = query.get("attr")
    text = str(query["text"])
    return str(stored or text[len(QUESTION) :].rstrip("?")).strip().lower()


def read_relevance(folder: Path) -> dict[str, list[str]]:
    relevant: dict[str, list[str]] = {}
    for row in read_jsonl(folder / "qrels.jsonl"):
        if int(str(row.get("score", 1))) > 0:
            relevant.setdefault(str(row["query-id"]), []).append(str(row["corpus-id"]))
    return relevant


def read_questions(folder: Path) -> list[dict[str, object]]:
    """The questions of a folder that have a relevant document, in file order."""
    relevant = read_relevance(folder)
    return [query for query in read_jsonl(folder / "queries.jsonl") if relevant.get(str(query["_id"]))]


def read_attribute_lists(folder: Path) -> tuple[tuple[str, ...], ...]:
    """The structured attribute list of every document of a generated world, in corpus order."""
    lists = []
    for row in read_jsonl(folder / "doc_attrs.jsonl"):
        listed = row["attrs"]
        if not isinstance(listed, list):
            message = f"{folder}/doc_attrs.jsonl: `attrs` is not a list"
            raise TypeError(message)
        lists.append(tuple(str(attribute) for attribute in listed))
    return tuple(lists)


def load_list_set(folder: Path, *, relevant_first: bool = False) -> ListSet:
    """Read a LIMIT-like folder. `relevant_first` puts the answer documents first (the order used for LIMIT)."""
    relevant = read_relevance(folder)
    documents = read_jsonl(folder / "corpus.jsonl")
    if relevant_first:
        answers = {doc for docs in relevant.values() for doc in docs}
        documents = [d for d in documents if d["_id"] in answers] + [d for d in documents if d["_id"] not in answers]
    position = {str(document["_id"]): index for index, document in enumerate(documents)}
    questions = read_questions(folder)
    if len(questions) > SAMPLED_QUERIES:
        keep = sorted(np.random.default_rng(0).choice(len(questions), SAMPLED_QUERIES, replace=False).tolist())
        questions = [questions[index] for index in keep]
    return ListSet(
        tuple(str(document["text"]) for document in documents),
        tuple(str(query["text"]) for query in questions),
        tuple(tuple(position[doc] for doc in relevant[str(query["_id"])]) for query in questions),
    )


def passage(document: dict[str, object]) -> str:
    return (str(document.get("title") or "") + " " + str(document["text"])).strip()


def load_beir(folder: Path, split: str = "test") -> BeirSet:
    """Read a BEIR collection: title and text joined, and the questions of one split that have a judged document."""
    grades: dict[str, dict[str, float]] = {}
    with (folder / "qrels" / f"{split}.tsv").open(encoding="utf-8") as lines:
        for row in csv.DictReader(lines, delimiter="\t"):
            if float(row["score"]) > 0:
                grades.setdefault(row["query-id"], {})[row["corpus-id"]] = float(row["score"])
    documents = read_jsonl(folder / "corpus.jsonl")
    questions = [query for query in read_jsonl(folder / "queries.jsonl") if str(query["_id"]) in grades]
    return BeirSet(
        tuple(str(document["_id"]) for document in documents),
        tuple(passage(document) for document in documents),
        tuple(str(query["_id"]) for query in questions),
        tuple(str(query["text"]) for query in questions),
        tuple(tuple(grades[str(query["_id"])].items()) for query in questions),
    )


def load_vocabulary() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Asked attributes and background attributes of each generated world (`v1` ... `v52`); none occurs in LIMIT."""
    packed = resources.files("notlimit").joinpath("assets/vocabulary.json.gz").read_bytes()
    vocabulary = json.loads(gzip.decompress(packed))
    return vocabulary["targets"], vocabulary["background"]


def load_control_attributes() -> frozenset[str]:
    """Attributes asked by our length and position control; training leaves them out, as in the paper."""
    packed = resources.files("notlimit").joinpath("assets/control_attributes.txt.gz").read_bytes()
    return frozenset(line.strip().lower() for line in gzip.decompress(packed).decode().splitlines() if line.strip())


def download(data: Path, names: tuple[str, ...]) -> None:
    """Fetch the public datasets into the data folder; a set that is already there is left alone."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  (only this command needs the network)

    for name in names:
        if name in LIMIT_SETS:
            folder = data / name
            folder.mkdir(parents=True, exist_ok=True)
            for file in ("corpus.jsonl", "queries.jsonl", "qrels.jsonl"):
                if not (folder / file).exists():
                    cached = hf_hub_download(LIMIT_SETS[name], file, repo_type="dataset")
                    shutil.copyfile(cached, folder / file)
        elif name == "msmarco":
            target = data / "msmarco" / "triplets.parquet"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(hf_hub_download(MARCO_REPO, MARCO_FILE, repo_type="dataset"), target)
        elif name in BEIR_SETS:
            if not (data / "beir" / name / "corpus.jsonl").exists():
                (data / "beir").mkdir(parents=True, exist_ok=True)
                archive = data / "beir" / f"{name}.zip"
                url = BEIR_URL.format(name=name)
                with urllib.request.urlopen(url) as response, archive.open("wb") as out:  # noqa: S310  (fixed https address)
                    shutil.copyfileobj(response, out)
                with zipfile.ZipFile(archive) as packed:
                    packed.extractall(data / "beir")
                archive.unlink()
        else:
            known = ", ".join((*LIMIT_SETS, "msmarco", *BEIR_SETS))
            message = f"unknown dataset {name!r}; choose from: {known}"
            raise ValueError(message)
        print(f"{name}: ready under {data}")
