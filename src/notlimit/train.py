"""Mixed LoRA training: attribute lists from our generated worlds and MS MARCO passages in one batch.

Every step holds 32 queries, namely 16 that ask for an attribute in a generated list ("Who likes X?", with documents
cut to 4, 8, 12, 16, 24 or 45 attributes) and 16 MS MARCO queries. Both minimise the same KL divergence at
temperature 0.05:

    list query        the target is uniform over its relevant documents
    MS MARCO query    the target is the softmax of the teacher (see teacher.py)

Each list query sees its relevant documents, up to 15 documents that share a word with the asked attribute, and
other documents. We first draw these other documents at random, and later replace them by the wrong documents that
the model itself ranks highest (re-mining). We train a rank-16 LoRA adapter on the query and value projections. The
model keeps its own pooling and its full embedding dimension, so nothing changes at inference time.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch.nn import functional

from notlimit.data import (
    asked_attribute,
    load_control_attributes,
    read_attribute_lists,
    read_jsonl,
    read_questions,
    read_relevance,
)
from notlimit.evaluate import DevSet, dev_score, load_dev_sets, semantic_change
from notlimit.models import Encoder, Side, count_tokens, get_spec, load_encoder, pool, tokenize
from notlimit.teacher import WORD, WORD_MODEL, QueryUnits, load_head, query_units, teacher_scores
from notlimit.worlds import held_out_targets, render

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

TEMPLATES = (
    "Which person is fond of {}?",
    "Find the one who enjoys {}.",
    "{}: who is into it?",
    "Name somebody that likes {}.",
    "Whose favourites include {}?",
    "who's a fan of {}",
)
POOL_BASE, POOL_STRIDE = (
    1 << 40,
    100_000,
)  # ids of re-mined documents: base + (world * loads + load) * stride + document
ORIGINAL_WORDING = 0.5  # how often a list query keeps its original wording
MASKED = -9.0  # below every cosine


@dataclass(frozen=True, slots=True)
class TrainConfig:
    model: str
    data: Path
    output: Path
    steps: int = 6000
    seed: int = 0
    queries_per_step: int = 32
    marco_per_step: int = 16
    temperature: float = 0.05
    lora_rank: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    clip: float = 5.0
    loads: tuple[int, ...] = (4, 8, 12, 16, 24, 45)
    word_sharing: int = 15
    other_candidates: int = 16
    marco_negatives: int = 15
    marco_queries: int = 40_000
    marco_triplets: int = 100_000
    remine_every: int = 1000  # 0 switches re-mining off
    remine_pool: int = 5000  # documents per world among which the model's best wrong documents are searched
    gate_steps: tuple[int, ...] = (1000, 2000)
    gate_minimum: float = -0.06  # the run stops when the mean development nDCG@10 change is below this
    snapshot_steps: tuple[int, ...] = ()
    train_worlds: int = 40
    queries_per_world: int | None = None  # None = all; a small number makes a quick test run
    query_tokens: int = 64
    list_tokens: int = 320
    passage_tokens: int = 256
    tokens_per_chunk: int | None = None  # None = the model's default
    log_every: int = 50
    device: str = "cuda"


@dataclass(frozen=True, slots=True)
class ListQuery:
    wordings: tuple[int, ...]  # the original question and its six rewordings (query text ids)
    candidates: tuple[int, ...]  # document ids: relevant first, then word-sharing, then the others
    relevant: int
    world: int
    relevant_rows: tuple[int, ...]  # positions in the world of the relevant and the word-sharing documents,
    sharing_rows: tuple[int, ...]  # which re-mining never replaces


@dataclass(frozen=True, slots=True)
class MarcoQuery:
    query: int
    candidates: tuple[int, ...]  # the positive passage first, then the mined negatives


@dataclass(frozen=True, slots=True)
class WorldPool:
    names: tuple[str, ...]
    attributes: tuple[tuple[str, ...], ...]
    sample: tuple[int, ...]  # documents of the world among which re-mining searches


@dataclass(frozen=True, slots=True)
class Chunk:
    rows: torch.Tensor  # positions of the chunk's texts in the step
    batch: dict[str, torch.Tensor]
    side: Side


class Texts:
    """Each distinct text once, under a running number (the same text is encoded and scored once per step)."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.limits: list[int] = []
        self._ids: dict[str, int] = {}

    def add(self, text: str, limit: int) -> int:
        known = self._ids.get(text)
        if known is not None:
            return known
        self._ids[text] = len(self.texts)
        self.texts.append(text)
        self.limits.append(limit)
        return len(self.texts) - 1


def log(started: float, message: str) -> None:
    print(f"[{time.time() - started:7.1f}s] {message}", flush=True)


def forbidden_attributes(data: Path) -> frozenset[str]:
    """Attributes that no training question may ask: those of LIMIT, of the held-out worlds and of our controls."""
    limit = frozenset(asked_attribute(query) for query in read_questions(data / "limit"))
    return limit | held_out_targets() | load_control_attributes()


@dataclass(frozen=True, slots=True)
class TrainWorld:
    names: tuple[str, ...]
    attributes: tuple[tuple[str, ...], ...]
    lowered: tuple[tuple[str, ...], ...]
    relevant: tuple[tuple[int, ...], ...]  # per question: positions of its two answer documents
    questions: tuple[str, ...]
    asked: tuple[str, ...]  # per question: the asked attribute in lower case


def read_world(folder: Path, forbidden: frozenset[str]) -> TrainWorld:
    """A training world without the questions whose attribute is asked by an evaluation set."""
    corpus = read_jsonl(folder / "corpus.jsonl")
    attributes = read_attribute_lists(folder)
    position = {str(document["_id"]): index for index, document in enumerate(corpus)}
    relevant = read_relevance(folder)
    allowed = [query for query in read_questions(folder) if asked_attribute(query) not in forbidden]
    return TrainWorld(
        tuple(str(document["text"]).split(" likes ", 1)[0] for document in corpus),
        attributes,
        tuple(tuple(attribute.lower() for attribute in listed) for listed in attributes),
        tuple(tuple(position[document] for document in relevant[str(query["_id"])]) for query in allowed),
        tuple(str(query["text"]) for query in allowed),
        tuple(asked_attribute(query) for query in allowed),
    )


def word_holders(world: TrainWorld, words: set[str]) -> dict[str, list[tuple[int, int]]]:
    """For each word of an asked attribute: the documents that have it, with the attribute position (-1 = the name)."""
    holders: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, (name, listed) in enumerate(zip(world.names, world.lowered, strict=True)):
        for word in set(WORD.findall(name.lower())) | {"likes"}:
            if word in words:
                holders[word].append((index, -1))
        for place, attribute in enumerate(listed):
            for word in set(WORD.findall(attribute)):
                if word in words:
                    holders[word].append((index, place))
    return holders


def first_candidates(
    cfg: TrainConfig,
    rng: np.random.Generator,
    world: TrainWorld,
    holders: dict[str, list[tuple[int, int]]],
    question: int,
    load: int,
) -> tuple[list[int], list[int], list[int]] | None:
    """Relevant, word-sharing and random documents of one question at one load; None when the cut removed the answer."""
    attribute = world.asked[question]
    answers = [document for document in world.relevant[question] if attribute in world.lowered[document][:load]]
    if not answers:
        return None
    taken = set(answers)
    sharing = sorted(
        {
            index
            for word in set(WORD.findall(attribute))
            for index, place in holders.get(word, ())
            if place < load and index not in taken
        }
    )
    hard: list[int] = (
        rng.choice(sharing, min(cfg.word_sharing, len(sharing)), replace=False).tolist() if sharing else []
    )
    taken |= set(hard)
    others: list[int] = []
    while len(others) < cfg.other_candidates + cfg.word_sharing - len(hard):
        index = int(rng.integers(0, len(world.names)))
        if index not in taken:
            taken.add(index)
            others.append(index)
    return answers, hard, others


def build_list_queries(
    cfg: TrainConfig, rng: np.random.Generator, documents: Texts, queries: Texts
) -> tuple[dict[int, list[ListQuery]], tuple[WorldPool, ...]]:
    """The list queries of every training world at every load, with their first candidates."""
    forbidden = forbidden_attributes(cfg.data)
    by_load: dict[int, list[ListQuery]] = {load: [] for load in cfg.loads}
    pools: list[WorldPool] = []
    for number in range(cfg.train_worlds):
        world = read_world(cfg.data / "worlds" / "train" / f"v{number + 1}", forbidden)
        asked = [int(index) for index in rng.permutation(len(world.questions))[: cfg.queries_per_world]]
        holders = word_holders(world, {word for question in asked for word in WORD.findall(world.asked[question])})
        for load in cfg.loads:  # one copy of the world per load
            for question in asked:
                found = first_candidates(cfg, rng, world, holders, question, load)
                if found is None:
                    continue
                answers, hard, others = found
                text = world.questions[question]
                item = text[len("Who likes ") :].rstrip("?")
                wordings = [queries.add(text, cfg.query_tokens)]
                wordings += [queries.add(template.format(item), cfg.query_tokens) for template in TEMPLATES]
                candidates = tuple(
                    documents.add(render(world.names[index], world.attributes[index][:load]), cfg.list_tokens)
                    for index in answers + hard + others
                )
                by_load[load].append(
                    ListQuery(tuple(wordings), candidates, len(answers), number, tuple(answers), tuple(hard))
                )
        sample = np.arange(len(world.names))
        if cfg.remine_every and 0 < cfg.remine_pool < len(world.names):
            chosen = np.random.default_rng(cfg.seed + 1 + number).choice(
                len(world.names), cfg.remine_pool, replace=False
            )
            sample = np.sort(chosen)
        pools.append(WorldPool(world.names, world.attributes, tuple(int(index) for index in sample)))
    if not all(by_load.values()):
        message = "a load has no list query: generate the worlds with `notlimit worlds` first"
        raise ValueError(message)
    return by_load, tuple(pools)


@torch.no_grad()
def unit_vectors(
    encoder: Encoder, model: torch.nn.Module, texts: list[str], side: Side, limit: int, size: int
) -> torch.Tensor:
    """Unit vectors on the model's device in half precision (the MS MARCO pool holds about 180,000 passages)."""
    vectors = torch.empty((len(texts), encoder.spec.width), dtype=torch.float16, device=encoder.device)
    order = np.argsort([len(text) for text in texts])
    prefix = encoder.prefix(side)
    for begin in range(0, len(texts), size):
        rows = order[begin : begin + size]
        batch = tokenize(encoder, [prefix + texts[row] for row in rows], limit)
        pooled = functional.normalize(pool(encoder, model, batch, side).float(), dim=-1).half()
        vectors[torch.as_tensor(rows, device=encoder.device)] = pooled
    return vectors


def build_marco_queries(
    cfg: TrainConfig, rng: np.random.Generator, encoder: Encoder, documents: Texts, queries: Texts
) -> list[MarcoQuery]:
    """MS MARCO queries with their positive passage and the passages the base model ranks highest among the pool."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    triplets = pq.ParquetFile(cfg.data / "msmarco" / "triplets.parquet").read().slice(0, cfg.marco_triplets).to_pylist()
    passages = sorted({row["positive"] for row in triplets} | {row["negative"] for row in triplets})
    passage_row = {text: row for row, text in enumerate(passages)}
    picked = rng.choice(len(triplets), cfg.marco_queries, replace=False)
    asked = [triplets[row]["query"] for row in picked]
    positive = [passage_row[triplets[row]["positive"]] for row in picked]
    pool_vectors = unit_vectors(encoder, encoder.model, passages, Side.DOCUMENT, cfg.passage_tokens, 64)
    query_vectors = unit_vectors(encoder, encoder.model, asked, Side.QUERY, cfg.query_tokens, 64)
    out: list[MarcoQuery] = []
    for begin in range(0, len(asked), 256):
        scores = query_vectors[begin : begin + 256].float() @ pool_vectors.float().T
        own = torch.as_tensor(positive[begin : begin + 256], device=encoder.device)
        scores[torch.arange(scores.shape[0], device=encoder.device), own] = MASKED
        top = torch.topk(scores, cfg.marco_negatives, dim=1).indices.cpu().numpy()
        for local in range(top.shape[0]):
            row = begin + local
            candidates = [documents.add(passages[positive[row]], cfg.passage_tokens)]
            candidates += [documents.add(passages[index], cfg.passage_tokens) for index in top[local]]
            out.append(MarcoQuery(queries.add(asked[row], cfg.query_tokens), tuple(candidates)))
    return out


def projection_names(model: torch.nn.Module) -> list[str]:
    """The query and value projections of the model's attention, whatever their names."""
    leaves = {name.rsplit(".", 1)[-1] for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
    for pair in (["q_proj", "v_proj"], ["query", "value"]):
        if set(pair) <= leaves:
            return pair
    message = f"no query and value projections found among {sorted(leaves)[:20]}"
    raise ValueError(message)


def make_chunks(encoder: Encoder, items: list[tuple[str, Side, int]], budget: int) -> list[Chunk]:
    """Split the texts of a step into chunks of at most `budget` padded tokens, similar lengths together."""
    tokens = [count_tokens(encoder, encoder.prefix(side) + text, limit) for text, side, limit in items]
    groups: list[list[int]] = []
    current: list[int] = []
    for row in sorted(range(len(items)), key=lambda row: (items[row][2], tokens[row])):
        if current and ((len(current) + 1) * tokens[row] > budget or items[row][2] != items[current[0]][2]):
            groups.append(current)
            current = []
        current.append(row)
    if current:
        groups.append(current)
    chunks = []
    for group in groups:
        side, limit = items[group[0]][1], items[group[0]][2]
        if any(items[row][1] is not side for row in group):
            message = "a chunk mixes queries and documents"
            raise ValueError(message)
        texts = [encoder.prefix(side) + items[row][0] for row in group]
        chunks.append(Chunk(torch.as_tensor(group, device=encoder.device), tokenize(encoder, texts, limit), side))
    return chunks


def document_text(cfg: TrainConfig, documents: Texts, pools: tuple[WorldPool, ...], identifier: int) -> str:
    if identifier < POOL_BASE:
        return documents.texts[identifier]
    copy, index = divmod(identifier - POOL_BASE, POOL_STRIDE)
    world, load = divmod(copy, len(cfg.loads))
    return render(pools[world].names[index], pools[world].attributes[index][: cfg.loads[load]])


def remine(
    cfg: TrainConfig,
    encoder: Encoder,
    model: torch.nn.Module,
    by_load: dict[int, list[ListQuery]],
    pools: tuple[WorldPool, ...],
    queries: Texts,
) -> tuple[dict[int, list[ListQuery]], int, int]:
    """Replace the random candidates of every list query by the wrong documents the model ranks highest."""
    size = 256 if encoder.spec.width <= 1024 else 64  # noqa: PLR2004
    replaced = slots = 0
    out: dict[int, list[ListQuery]] = {}
    model.eval()
    for load_index, load in enumerate(cfg.loads):
        current = list(by_load[load])
        for world, world_pool in enumerate(pools):
            rows = [row for row, query in enumerate(current) if query.world == world]
            if not rows:
                continue
            texts = [
                render(world_pool.names[index], world_pool.attributes[index][:load]) for index in world_pool.sample
            ]
            pool_vectors = unit_vectors(encoder, model, texts, Side.DOCUMENT, cfg.list_tokens, size)
            asked = [queries.texts[current[row].wordings[0]] for row in rows]
            scores = (
                unit_vectors(encoder, model, asked, Side.QUERY, cfg.query_tokens, size).float() @ pool_vectors.float().T
            )
            pool_row = {index: place for place, index in enumerate(world_pool.sample)}
            fills = [
                len(current[row].candidates) - current[row].relevant - len(current[row].sharing_rows) for row in rows
            ]
            for local, row in enumerate(rows):
                fixed = [
                    pool_row[index]
                    for index in (*current[row].relevant_rows, *current[row].sharing_rows)
                    if index in pool_row
                ]
                if fixed:
                    scores[local, torch.as_tensor(fixed, device=encoder.device)] = MASKED
            top = torch.topk(scores, max(fills), dim=1).indices.cpu().numpy()
            base = POOL_BASE + (world * len(cfg.loads) + load_index) * POOL_STRIDE
            for local, row in enumerate(rows):
                query, fill = current[row], fills[local]
                kept = query.candidates[: len(query.candidates) - fill]
                mined = tuple(base + world_pool.sample[place] for place in top[local, :fill])
                replaced += len(set(mined) - set(query.candidates[len(kept) :]))
                slots += fill
                current[row] = replace(query, candidates=kept + mined)
        out[load] = current
    model.train()
    return out, replaced, slots


def draw_step(
    cfg: TrainConfig,
    rng: np.random.Generator,
    number: int,
    by_load: dict[int, list[ListQuery]],
    marco: list[MarcoQuery],
    texts: tuple[Texts, Texts, tuple[WorldPool, ...]],
) -> Step:
    """Draw the queries of one step: list queries at random loads and wordings, then MS MARCO queries."""
    documents, queries, pools = texts
    batch: list[tuple[int, tuple[int, ...], int | None]] = []
    for _ in range(cfg.queries_per_step - cfg.marco_per_step):
        load = cfg.loads[int(rng.integers(0, len(cfg.loads)))]
        query = by_load[load][int(rng.integers(0, len(by_load[load])))]
        original = rng.random() < ORIGINAL_WORDING
        wording = query.wordings[0] if original else query.wordings[1 + int(rng.integers(0, len(TEMPLATES)))]
        batch.append((wording, query.candidates, query.relevant))
    for _ in range(cfg.marco_per_step):
        passage_query = marco[int(rng.integers(0, len(marco)))]
        batch.append((passage_query.query, passage_query.candidates, None))
    needed = sorted({identifier for _, candidates, _ in batch for identifier in candidates})
    return Step(
        number,
        tuple(batch),
        tuple(needed),
        tuple(document_text(cfg, documents, pools, identifier) for identifier in needed),
        tuple(documents.limits[identifier] if identifier < POOL_BASE else cfg.list_tokens for identifier in needed),
        tuple(queries.texts[query] for query, _, _ in batch),
    )


def base_only(model: torch.nn.Module) -> AbstractContextManager[None]:
    """Run the model without its adapter inside this context (PEFT's switch)."""
    switch = cast("Callable[[], AbstractContextManager[None]]", model.disable_adapter)
    return switch()


def save_adapter(model: torch.nn.Module, folder: Path) -> None:
    save = cast("Callable[[str], None]", model.save_pretrained)
    save(str(folder))


@dataclass(frozen=True, slots=True)
class Step:
    """The queries of one step and the distinct texts they need."""

    number: int
    batch: tuple[tuple[int, tuple[int, ...], int | None], ...]  # query text, candidates, relevant (None = MS MARCO)
    document_ids: tuple[int, ...]  # the distinct candidate documents, sorted
    documents: tuple[str, ...]
    limits: tuple[int, ...]
    queries: tuple[str, ...]

    def rows(self, candidates: tuple[int, ...]) -> list[int]:
        """Positions of candidate documents among the texts of the step."""
        place = {identifier: row for row, identifier in enumerate(self.document_ids)}
        return [place[identifier] for identifier in candidates]


def base_vectors(encoder: Encoder, model: torch.nn.Module, step: Step, chunks: list[Chunk]) -> torch.Tensor:
    """Pass 0: unit vectors of the base model for the MS MARCO queries and their candidates (NaN elsewhere)."""
    device = encoder.device
    taught = torch.zeros(len(step.documents) + len(step.queries), dtype=torch.bool, device=device)
    for row, (_, candidates, relevant) in enumerate(step.batch):
        if relevant is None:
            taught[len(step.documents) + row] = True
            taught[torch.as_tensor(step.rows(candidates), device=device)] = True
    base = torch.full((len(taught), encoder.spec.width), float("nan"), device=device)
    model.eval()
    with torch.no_grad(), base_only(model):
        for chunk in chunks:
            if bool(taught[chunk.rows].any()):
                base[chunk.rows] = functional.normalize(pool(encoder, model, chunk.batch, chunk.side).float(), dim=-1)
    model.train()
    return base


def step_loss(
    cfg: TrainConfig, step: Step, vectors: torch.Tensor, base: torch.Tensor, units: tuple[QueryUnits, ...]
) -> torch.Tensor:
    """Mean over the queries of KL(target || softmax(cosine / T)) over each query's candidates."""
    first_query = len(step.documents)
    loss = torch.zeros((), device=vectors.device)
    for row, (query, candidates, relevant) in enumerate(step.batch):
        rows = torch.as_tensor(step.rows(candidates), device=vectors.device)
        if relevant is None:
            cosine = base[first_query + row] @ base[rows].T
            texts = [step.documents[index] for index in step.rows(candidates)]
            target = functional.softmax(teacher_scores(cosine, units[query], texts) / cfg.temperature, dim=-1)
        else:
            target = torch.zeros(len(candidates), device=vectors.device)
            target[:relevant] = 1.0 / relevant
        cosines = (
            functional.normalize(vectors[first_query + row], dim=-1) @ functional.normalize(vectors[rows], dim=-1).T
        )
        predicted = functional.log_softmax(cosines / cfg.temperature, dim=-1)
        loss = loss + functional.kl_div(predicted, target, reduction="sum")
    return loss / len(step.batch)


def train_step(
    cfg: TrainConfig, encoder: Encoder, model: torch.nn.Module, step: Step, units: tuple[QueryUnits, ...], budget: int
) -> float:
    """Leave the gradients of one step on the adapter and return the loss.

    The step is computed in chunks (the gradient-cache scheme): pass 1 encodes every text without a graph, the loss
    gives the gradient with respect to the vectors, and pass 2 encodes chunk by chunk with a graph and sends these
    gradients back. The dropout masks of the two passes are made equal by seeding each chunk.
    """
    items = [(text, Side.DOCUMENT, limit) for text, limit in zip(step.documents, step.limits, strict=True)]
    items += [(text, Side.QUERY, cfg.query_tokens) for text in step.queries]
    chunks = make_chunks(encoder, items, budget)
    base = base_vectors(encoder, model, step, chunks)
    vectors = torch.empty((len(items), encoder.spec.width), device=encoder.device)
    with torch.no_grad():  # pass 1: all vectors, no graph
        for index, chunk in enumerate(chunks):
            torch.manual_seed(cfg.seed * 10**9 + step.number * 1000 + index)
            vectors[chunk.rows] = pool(encoder, model, chunk.batch, chunk.side).float()
    vectors.requires_grad = True
    loss = step_loss(cfg, step, vectors, base, units)
    if not torch.isfinite(loss):
        message = f"the loss is not finite at step {step.number}"
        raise FloatingPointError(message)
    loss.backward()  # type: ignore[no-untyped-call]  # torch does not annotate Tensor.backward
    gradient = vectors.grad
    if gradient is None:
        message = "no gradient reached the vectors"
        raise RuntimeError(message)
    for index, chunk in enumerate(chunks):  # pass 2: chunk by chunk with a graph
        torch.manual_seed(cfg.seed * 10**9 + step.number * 1000 + index)
        sent_back = (pool(encoder, model, chunk.batch, chunk.side).float() * gradient[chunk.rows]).sum()
        sent_back.backward()  # type: ignore[no-untyped-call]  # torch does not annotate Tensor.backward
    return float(loss.detach())


def measure_dev(
    encoder: Encoder, model: torch.nn.Module, dev_sets: tuple[DevSet, ...], *, adapter: bool
) -> dict[str, float]:
    model.eval()
    with contextlib.nullcontext() if adapter else base_only(model):
        scores = {dev.name: dev_score(encoder, model, dev) for dev in dev_sets}
    model.train()
    return scores


def train(cfg: TrainConfig) -> Path | None:  # noqa: PLR0915
    """Train one adapter. Returns its folder, or None when the development gate stopped the run."""
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415

    started = time.time()
    if cfg.output.exists():
        message = f"{cfg.output} exists: nothing is overwritten"
        raise FileExistsError(message)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)
    documents, queries = Texts(), Texts()
    by_load, pools = build_list_queries(cfg, rng, documents, queries)
    log(started, "list queries per load: " + ", ".join(f"{load}: {len(found):,}" for load, found in by_load.items()))
    encoder = load_encoder(get_spec(cfg.model), device)
    encoder.model.requires_grad_(requires_grad=False)
    marco = build_marco_queries(cfg, rng, encoder, documents, queries)
    log(started, f"MS MARCO: {len(marco):,} queries with {cfg.marco_negatives} mined negatives each")
    word_encoder = encoder if cfg.model == WORD_MODEL else load_encoder(get_spec(WORD_MODEL), device)
    units = query_units(word_encoder, load_head(device), queries.texts, cfg.query_tokens)
    del word_encoder
    torch.cuda.empty_cache()
    log(started, f"teacher: gains and word weights of {len(units):,} query texts")

    lora = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=2 * cfg.lora_rank,
        lora_dropout=cfg.lora_dropout,
        target_modules=projection_names(encoder.model),
        bias="none",
    )
    model: torch.nn.Module = get_peft_model(encoder.model, lora)
    model.train()
    weights = [weight for weight in model.parameters() if weight.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=cfg.learning_rate, weight_decay=0.0)
    budget = cfg.tokens_per_chunk or encoder.spec.tokens_per_chunk
    trained = sum(weight.numel() for weight in weights)
    log(started, f"{encoder.spec.hf_id}: {trained:,} adapter weights, {budget:,} tokens per chunk")

    dev_sets = load_dev_sets(cfg.data) if cfg.gate_steps else ()
    dev_before = measure_dev(encoder, model, dev_sets, adapter=False) if dev_sets else {}
    curve: list[dict[str, float]] = []
    gates: list[dict[str, object]] = []
    recent: list[float] = []
    for number in range(1, cfg.steps + 1):
        step = draw_step(cfg, rng, number, by_load, marco, (documents, queries, pools))
        optimizer.zero_grad(set_to_none=True)
        loss = train_step(cfg, encoder, model, step, units, budget)
        torch.nn.utils.clip_grad_norm_(weights, cfg.clip)
        optimizer.step()
        recent.append(loss)
        if number == 1:
            log(started, f"step 1: loss {loss:.4f}; {len(step.documents)} documents")
        if number % cfg.log_every == 0 or number == cfg.steps:
            curve.append({"step": number, "loss": float(np.mean(recent)), "seconds": round(time.time() - started, 1)})
            log(started, f"step {number}/{cfg.steps}: loss {curve[-1]['loss']:.4f}")
            recent = []
        if cfg.remine_every and number % cfg.remine_every == 0 and number < cfg.steps:
            by_load, replaced, slots = remine(cfg, encoder, model, by_load, pools, queries)
            log(started, f"re-mining after step {number}: {replaced:,} of {slots:,} candidates are new")
        if number in cfg.snapshot_steps and number < cfg.steps:
            save_adapter(model, cfg.output.with_name(f"{cfg.output.name}-step{number}"))
        if number in cfg.gate_steps:
            now = measure_dev(encoder, model, dev_sets, adapter=True)
            change = semantic_change(dev_before, now)
            gates.append({"step": number, "scores": now, "mean_ndcg_change": change})
            log(started, f"development after step {number}: mean nDCG@10 change {change:+.4f} | " + json.dumps(now))
            if change < cfg.gate_minimum:
                log(started, f"the gate of {cfg.gate_minimum} is not met: the run stops here and saves no adapter")
                return None
    save_adapter(model, cfg.output)
    record = {
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(cfg).items()},
        "model": encoder.spec.hf_id,
        "development_before": dev_before,
        "gates": gates,
        "loss_curve": curve,
        "seconds": round(time.time() - started, 1),
    }
    with (cfg.output / "training.json").open("w") as out:
        json.dump(record, out, indent=1)
    log(started, f"adapter saved in {cfg.output}")
    return cfg.output
