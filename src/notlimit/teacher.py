"""The teacher for the MS MARCO queries: the cosine of the base model plus exact word overlap.

To keep the semantic search performance, we train every MS MARCO query towards the ranking of a teacher:

    teacher(q, d) = cosine_base(q, d) + gain(q) * sigmoid((share(q, d) - 0.7) / 0.05)

Here, share(q, d) is the weighted fraction of the query's units (words and adjacent word pairs) that occur in the
document. The weights of the words and the gain of a query come from a small frozen head on the token states of
Qwen3-Embedding-0.6B (two linear maps, which we provide in assets/lexical_head.safetensors). We only use the teacher
during training. The finetuned model is scored by its cosine alone.
"""

from __future__ import annotations

import itertools
import re
from collections import defaultdict
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

from notlimit.models import Encoder, Side

if TYPE_CHECKING:
    from collections.abc import Sequence

WORD = re.compile(r"[a-z0-9]+")
QUERY_WORD = re.compile(r"[A-Za-z0-9]+")
HEAD_WIDTH = 1024
WORD_MODEL = "qwen3-0.6b"


@dataclass(frozen=True, slots=True)
class QueryUnits:
    """What the word part of the teacher knows about one query."""

    gain: float
    units: tuple[str, ...]  # words and adjacent word pairs
    weights: tuple[float, ...]  # their weights, summing to one


@dataclass(frozen=True, slots=True)
class LexicalHead:
    weights: torch.nn.Linear  # token state -> weight of the token (after softplus)
    gain: torch.nn.Linear  # mean token state -> gain of the query (after sigmoid)


def load_head(device: torch.device) -> LexicalHead:
    from safetensors.torch import load_file  # noqa: PLC0415

    with resources.as_file(resources.files("notlimit").joinpath("assets/lexical_head.safetensors")) as path:
        state = load_file(str(path))
    weights, gain = torch.nn.Linear(HEAD_WIDTH, 1), torch.nn.Linear(HEAD_WIDTH, 1)
    weights.load_state_dict({"weight": state["weights.weight"], "bias": state["weights.bias"]})
    gain.load_state_dict({"weight": state["gain.weight"], "bias": state["gain.bias"]})
    return LexicalHead(weights.to(device).eval(), gain.to(device).eval())


def document_units(text: str) -> frozenset[str]:
    """The words and adjacent word pairs of a document."""
    words = WORD.findall(text.lower())
    return frozenset(words) | frozenset(f"{first} {second}" for first, second in itertools.pairwise(words))


def unit_weights(text: str, spans: Sequence[tuple[int, int]], token_weights: Sequence[float]) -> dict[str, float]:
    """Weights of a query's words and adjacent word pairs from the weights of its tokens.

    A word weighs the sum of the tokens that overlap it; a pair weighs twice the lighter of its two words.
    The weights are divided by their total; a query without any weight has no units.
    """
    words = [(found.start(), found.end(), found.group().lower()) for found in QUERY_WORD.finditer(text)]
    by_word: dict[str, float] = defaultdict(float)
    for weight, (start, end) in zip(token_weights, spans, strict=True):
        for word_start, word_end, word in words:
            if word_start < end and start < word_end:
                by_word[word] += float(weight)
    units = dict(by_word)
    sequence = [word for _, _, word in words]
    for first, second in itertools.pairwise(sequence):
        pair = f"{first} {second}"
        units[pair] = units.get(pair, 0.0) + 2 * min(by_word.get(first, 0.0), by_word.get(second, 0.0))
    total = sum(units.values())
    return {unit: weight / total for unit, weight in units.items()} if total > 0 else {}


@torch.no_grad()
def query_units(
    encoder: Encoder, head: LexicalHead, texts: Sequence[str], max_length: int = 64, batch_size: int = 128
) -> tuple[QueryUnits, ...]:
    """Gain and unit weights of every query text, from the frozen Qwen3-Embedding-0.6B and the lexical head."""
    if encoder.spec.name != WORD_MODEL:
        message = f"the lexical head reads the states of {WORD_MODEL}, not of {encoder.spec.name}"
        raise ValueError(message)
    prefix = encoder.prefix(Side.QUERY)
    out: list[QueryUnits] = [QueryUnits(0.0, (), ())] * len(texts)
    order = np.argsort([len(text) for text in texts])
    for begin in range(0, len(texts), batch_size):
        rows = order[begin : begin + batch_size]
        batch = encoder.tokenizer(
            [prefix + texts[row] for row in rows],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = batch.pop("offset_mapping")
        inputs = {key: value.to(encoder.device) for key, value in batch.items()}
        states = encoder.model(**inputs).last_hidden_state
        own = (offsets[:, :, 1] > offsets[:, :, 0]) & (offsets[:, :, 0] >= len(prefix)) & batch["attention_mask"].bool()
        for local, row in enumerate(rows):
            if not own[local].any():
                continue
            token_states = states[local][own[local].to(encoder.device)].float()
            token_weights = functional.softplus(head.weights(token_states)).squeeze(-1).cpu().tolist()
            gain = float(torch.sigmoid(head.gain(token_states.mean(0)))[0])
            spans = [(int(start), int(end)) for start, end in (offsets[local][own[local]] - len(prefix)).tolist()]
            units = unit_weights(texts[row], spans, token_weights)
            out[row] = QueryUnits(gain, tuple(units), tuple(units.values()))
    return tuple(out)


def share(query: QueryUnits, document: frozenset[str]) -> float:
    """Weighted fraction of the query's units that occur in the document (between 0 and 1)."""
    return float(sum(weight for unit, weight in zip(query.units, query.weights, strict=True) if unit in document))


def teacher_scores(
    cosine: torch.Tensor, query: QueryUnits, documents: Sequence[str], threshold: float = 0.7, softness: float = 0.05
) -> torch.Tensor:
    """The teacher's score of each candidate document of one query, given the base model's cosines."""
    shares = torch.tensor([share(query, document_units(text)) for text in documents], dtype=torch.float32)
    return cosine + query.gain * torch.sigmoid((shares.to(cosine.device) - threshold) / softness)
