"""The eleven embedding models of the paper.

We keep here how each model is loaded, which prompt it gets, and how its tokens are pooled into one vector. Since
training and evaluation both go through `tokenize`, `pool` and `encode`, a text is always encoded in the same way
(prefix, end-of-sequence token, pooling, and the two-sided attention of GritLM).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, assert_never, cast

import numpy as np
import torch
from torch.nn import functional

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

QWEN_INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
GRIT_QUERY = "<|user|>\nGiven a web search query, retrieve relevant passages that answer the query\n<|embed|>\n"
LLAMA_BASE = "meta-llama/Llama-3.1-8B-Instruct"
WIDE = 4096


class Pooling(Enum):
    LAST = "last"  # the last token that is not padding
    CLS = "cls"  # the first token
    MEAN = "mean"  # the mean over all tokens
    MEAN_TEXT = "mean_text"  # the mean over the tokens after the prompt (GritLM)


class Loader(Enum):
    PLAIN = "plain"
    JINA_V5 = "jina_v5"  # a Qwen3 backbone whose retrieval adapter is merged at load
    PROMPTRIEVER = "promptriever"  # an adapter on Llama-3.1-8B-Instruct, merged at load
    GRITLM = "gritlm"  # a Mistral-7B that embeds with two-sided attention


class Side(Enum):
    QUERY = "query"
    DOCUMENT = "document"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    hf_id: str
    width: int
    pooling: Pooling
    query_prefix: str = ""
    document_prefix: str = ""
    append_eos: bool = False
    loader: Loader = Loader.PLAIN
    large: bool = False  # 4B parameters and more: smaller batches

    @property
    def tokens_per_chunk(self) -> int:
        """Padded tokens of one training chunk, which sets the peak memory of a step."""
        if self.width == WIDE:
            return 4096
        return 6144 if self.large else 8192

    @property
    def batch_size(self) -> int:
        return 32 if self.large else 128


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("qwen3-0.6b", "Qwen/Qwen3-Embedding-0.6B", 1024, Pooling.LAST, QWEN_INSTRUCTION),
    ModelSpec("qwen3-4b", "Qwen/Qwen3-Embedding-4B", 2560, Pooling.LAST, QWEN_INSTRUCTION, large=True),
    ModelSpec("qwen3-8b", "Qwen/Qwen3-Embedding-8B", 4096, Pooling.LAST, QWEN_INSTRUCTION, large=True),
    ModelSpec(
        "promptriever-8b",
        "samaya-ai/promptriever-llama3.1-8b-instruct-v1",
        4096,
        Pooling.LAST,
        "query:  ",
        "passage:  ",
        append_eos=True,
        loader=Loader.PROMPTRIEVER,
        large=True,
    ),
    ModelSpec(
        "e5-mistral-7b",
        "intfloat/e5-mistral-7b-instruct",
        4096,
        Pooling.LAST,
        QWEN_INSTRUCTION,
        append_eos=True,
        large=True,
    ),
    ModelSpec(
        "gritlm-7b",
        "GritLM/GritLM-7B",
        4096,
        Pooling.MEAN_TEXT,
        GRIT_QUERY,
        "<|embed|>\n",
        loader=Loader.GRITLM,
        large=True,
    ),
    ModelSpec("bge-m3", "BAAI/bge-m3", 1024, Pooling.CLS),
    ModelSpec("arctic-embed-l-v2", "Snowflake/snowflake-arctic-embed-l-v2.0", 1024, Pooling.CLS, "query: "),
    ModelSpec(
        "jina-v5-small",
        "jinaai/jina-embeddings-v5-text-small",
        1024,
        Pooling.LAST,
        "Query: ",
        "Document: ",
        loader=Loader.JINA_V5,
    ),
    ModelSpec("harrier-270m", "microsoft/harrier-oss-v1-270m", 640, Pooling.LAST, QWEN_INSTRUCTION),
    ModelSpec("harrier-0.6b", "microsoft/harrier-oss-v1-0.6b", 1024, Pooling.LAST, QWEN_INSTRUCTION),
)


def get_spec(name: str) -> ModelSpec:
    for spec in MODELS:
        if spec.name == name:
            return spec
    known = ", ".join(spec.name for spec in MODELS)
    message = f"unknown model {name!r}; choose one of: {known}"
    raise ValueError(message)


@dataclass(frozen=True, slots=True)
class Encoder:
    """A loaded model with its tokenizer. The weights are the only mutable part."""

    spec: ModelSpec
    tokenizer: Any  # transformers ships no types for its tokenizers
    model: torch.nn.Module
    device: torch.device

    def prefix(self, side: Side) -> str:
        return self.spec.query_prefix if side is Side.QUERY else self.spec.document_prefix


class TwoSidedMistral(torch.nn.Module):
    """GritLM-7B for embedding: a Mistral-7B in which every token sees every token that is not padding.

    The checkpoint's own modelling code does not load under the pinned transformers version, so we use the library's
    Mistral model with the same weights and hand it a ready four-dimensional attention mask.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.m = model
        self.config = model.config

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return cast("Callable[[], torch.nn.Embedding]", self.m.get_input_embeddings)()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> Any:  # noqa: ANN401
        dtype = self.get_input_embeddings().weight.dtype
        length = input_ids.shape[1]
        mask = torch.zeros((input_ids.shape[0], 1, length, length), dtype=dtype, device=input_ids.device)
        mask = mask.masked_fill(~attention_mask[:, None, None, :].bool(), torch.finfo(dtype).min)
        return self.m(input_ids=input_ids, attention_mask=mask, **kwargs)


def default_dtype(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def load_encoder(spec: ModelSpec, device: torch.device, dtype: torch.dtype | None = None) -> Encoder:
    """Load a model as the paper uses it; the files come from the Hugging Face hub on first use."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415  (heavy imports stay out of `notlimit law`)
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

    dtype = dtype or default_dtype(device)
    match spec.loader:
        case Loader.PLAIN:
            tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
            model = AutoModel.from_pretrained(spec.hf_id, dtype=dtype)
        case Loader.JINA_V5:
            from transformers.models.qwen3 import Qwen3Config, Qwen3Model  # noqa: PLC0415

            snapshot = snapshot_download(spec.hf_id)
            tokenizer = AutoTokenizer.from_pretrained(snapshot)
            config = Qwen3Config.from_pretrained(snapshot)
            backbone = Qwen3Model.from_pretrained(snapshot, config=config, dtype=dtype)
            model = PeftModel.from_pretrained(backbone, f"{snapshot}/adapters/retrieval").merge_and_unload()
        case Loader.PROMPTRIEVER:
            tokenizer = AutoTokenizer.from_pretrained(LLAMA_BASE)
            backbone = AutoModel.from_pretrained(LLAMA_BASE, dtype=dtype)
            model = PeftModel.from_pretrained(backbone, spec.hf_id).merge_and_unload()
        case Loader.GRITLM:
            from transformers import MistralModel  # noqa: PLC0415

            snapshot = snapshot_download(spec.hf_id)
            tokenizer = AutoTokenizer.from_pretrained(snapshot)
            model = TwoSidedMistral(MistralModel.from_pretrained(snapshot, dtype=dtype))
        case _:
            assert_never(spec.loader)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return Encoder(spec, tokenizer, model.to(device).eval(), device)


def tokenize(encoder: Encoder, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
    """Tokens of texts that already carry their prefix; models that need it get the end-of-sequence token."""
    tokenizer = encoder.tokenizer
    if encoder.spec.append_eos:
        plain = tokenizer(texts, truncation=True, max_length=max_length - 1, add_special_tokens=True)
        ended = {
            "input_ids": [[*ids, tokenizer.eos_token_id] for ids in plain["input_ids"]],
            "attention_mask": [[*mask, 1] for mask in plain["attention_mask"]],
        }
        batch = tokenizer.pad(ended, padding=True, return_tensors="pt")
    else:
        batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {key: batch[key].to(encoder.device) for key in ("input_ids", "attention_mask")}


def count_tokens(encoder: Encoder, text: str, max_length: int) -> int:
    if encoder.spec.append_eos:
        ids = encoder.tokenizer(text, truncation=True, max_length=max_length - 1, add_special_tokens=True)
        return len(ids["input_ids"]) + 1
    return len(encoder.tokenizer(text, truncation=True, max_length=max_length)["input_ids"])


def pool(encoder: Encoder, model: torch.nn.Module, batch: dict[str, torch.Tensor], side: Side) -> torch.Tensor:
    """The vector of each text of a batch, not normalised. `model` is the encoder's model or an adapter on it."""
    states: torch.Tensor = model(**batch).last_hidden_state
    mask = batch["attention_mask"]
    match encoder.spec.pooling:
        case Pooling.LAST:
            return states[torch.arange(states.shape[0], device=states.device), mask.sum(1) - 1]
        case Pooling.CLS:
            return states[:, 0]
        case Pooling.MEAN:
            return (states * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        case Pooling.MEAN_TEXT:
            prompt = len(encoder.tokenizer(encoder.prefix(side), add_special_tokens=True)["input_ids"])
            text = mask.clone()
            text[:, :prompt] = 0
            return (states * text.unsqueeze(-1)).sum(1) / text.sum(1, keepdim=True).clamp(min=1)
        case _:
            assert_never(encoder.spec.pooling)


@torch.no_grad()
def encode(
    encoder: Encoder,
    model: torch.nn.Module,
    texts: list[str],
    side: Side,
    max_length: int = 320,
    batch_size: int | None = None,
) -> npt.NDArray[np.float32]:
    """Unit vectors of the texts, in their order; similar lengths are encoded together."""
    size = batch_size or encoder.spec.batch_size
    order = np.argsort([len(text) for text in texts])
    prefix = encoder.prefix(side)
    vectors = np.empty((len(texts), encoder.spec.width), dtype=np.float32)
    for start in range(0, len(texts), size):
        rows = order[start : start + size]
        batch = tokenize(encoder, [prefix + texts[row] for row in rows], max_length)
        pooled = pool(encoder, model, batch, side).float()
        vectors[rows] = functional.normalize(pooled, dim=-1).cpu().numpy()
    return vectors
