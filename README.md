# Not the LIMIT

Code for our paper on why single-vector embedding models fail on [LIMIT](https://huggingface.co/datasets/orionweller/LIMIT), and how we can fix it (under review).

Modern embedding models fail badly on LIMIT, a simple benchmark that asks for one attribute ("Who likes quokkas?") inside documents that list 45 attributes. Surprisingly to us, exact matching itself works well: with one attribute per document, every model we tested finds it. What hurts is that many attributes have to share one vector. Since the embedding dimension is not what stops these models, we ask whether finetuning can fix it.

In this repository, we provide everything you need to do so yourself. You download the data and a model, train a small LoRA adapter, and end up with one dense vector per document that serves exact matching on LIMIT while staying close to the model's semantic search performance on BEIR. Nothing changes at inference time: the finetuned model is still scored with a plain cosine.

## Setup

We use [uv](https://docs.astral.sh/uv/) for the environment. All versions are pinned in `uv.lock`.

After cloning this repository, install the environment from its folder:

```bash
cd not-the-limit
uv sync
```

## Train your own adapter in four commands

```bash
uv run notlimit download                                   # LIMIT, MS MARCO triplets, five BEIR collections
uv run notlimit worlds                                     # 40 training worlds and the held-out world
uv run notlimit train --model qwen3-0.6b --output runs/qwen3-0.6b
uv run notlimit evaluate --model qwen3-0.6b --adapter runs/qwen3-0.6b
```

The model itself is downloaded from the Hugging Face hub the first time you use it. To see first that the whole code runs on your machine, add `--quick` to the training command. This takes a few minutes and is not a real run.

Without `--adapter`, the last command scores the base model, so you can see the difference for yourself. By default it reports Recall@2, @10, @20 and @100 on LIMIT and on the held-out world, and nDCG@10 on NFCorpus, SciFact, ArguAna, SCIDOCS and FiQA. Other sets can be chosen with `--sets`, for example `--sets limit-small,limit-small-synonyms`.

## What to expect

The table shows Recall@10 before and after training, and what it costs on BEIR. LIMIT was never seen during training, and neither were its attributes. The held-out world has the layout of LIMIT (46 relevant documents among 50,000) with attributes that no training question asks for.

| `--model` | Hugging Face model | Dim. | LIMIT | Held-out world | BEIR-5 change | Training |
|---|---|---|---|---|---|---|
| `gritlm-7b` | [GritLM/GritLM-7B](https://huggingface.co/GritLM/GritLM-7B) | 4,096 | 0.030 → **0.860** | 0.043 → **0.980** | −0.005 | 25 h, 38 GB (H200) |
| `qwen3-8b` | [Qwen/Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) | 4,096 | 0.019 → **0.800** | 0.024 → **0.855** | −0.037 | 24 h, 43 GB (H200) |
| `promptriever-8b` | [samaya-ai/promptriever-llama3.1-8b-instruct-v1](https://huggingface.co/samaya-ai/promptriever-llama3.1-8b-instruct-v1) | 4,096 | 0.065 → **0.704** | 0.106 → **0.806** | −0.022 | 22 h, 38 GB (H200) |
| `qwen3-4b` | [Qwen/Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | 2,560 | 0.022 → **0.689** | 0.036 → **0.766** | −0.035 | 17 h, 41 GB (H200) |
| `e5-mistral-7b` | [intfloat/e5-mistral-7b-instruct](https://huggingface.co/intfloat/e5-mistral-7b-instruct) | 4,096 | 0.035 → **0.600** | 0.042 → **0.740** | −0.016 | 24 h, 37 GB (H200) |
| `harrier-0.6b` | [microsoft/harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) | 1,024 | 0.032 → **0.415** | 0.035 → **0.502** | −0.047 | 13 h, 16 GB (L40S) |
| `jina-v5-small` | [jinaai/jina-embeddings-v5-text-small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small) | 1,024 | 0.015 → **0.411** | 0.020 → **0.499** | −0.025 | 13 h, 16 GB (L40S) |
| `qwen3-0.6b` | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 1,024 | 0.018 → **0.340** | 0.022 → **0.387** | −0.041 | 15 h, 21 GB (A100) |
| `harrier-270m` | [microsoft/harrier-oss-v1-270m](https://huggingface.co/microsoft/harrier-oss-v1-270m) | 640 | 0.021 → **0.257** | 0.026 → **0.276** | −0.051 | 5 h, 6 GB (L40S) |
| `arctic-embed-l-v2` | [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0) | 1,024 | 0.008 → **0.112** | 0.011 → **0.134** | −0.015 | 6 h, 7 GB (L40S) |
| `bge-m3` | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | 1,024 | 0.019 → **0.087** | 0.033 → **0.122** | −0.005 | 6 h, 7 GB (L40S) |

LIMIT and Held-out world are Recall@10 among 50,000 documents (base → finetuned). BEIR-5 change is the mean nDCG@10 change over the five collections. Training gives the time of our run with 6,000 steps on one GPU and its peak memory. These numbers come from one run per model, so yours can differ a bit.

We see that the large decoder-based models gain the most. On the other hand, the two encoder-only models (Arctic-Embed and BGE-M3) improve much less, so we would not recommend this recipe for them.

## How the training works

Every step holds 32 queries, namely 16 that ask for an attribute in a generated list and 16 MS MARCO queries.

- **Attribute lists.** We generate 40 LIMIT-like worlds with a fresh vocabulary (`notlimit worlds`). No attribute of LIMIT occurs in them, and no attribute that the held-out world asks for is ever asked during training. In these worlds every question has its own two relevant documents. This matters, because in LIMIT all relevant documents are the same 46 documents, so a model that is trained on LIMIT itself can simply learn to favour those documents. Documents are cut to 4, 8, 12, 16, 24 or 45 attributes, and half of the questions are reworded.
- **MS MARCO.** To keep the semantic search performance, the other half of the batch are MS MARCO queries. Their target comes from a teacher that adds exact word overlap to the cosine of the base model (`teacher.py`). The teacher is only used during training.
- **Hard candidates.** Each list query sees its relevant documents, up to 15 documents that share a word with the asked attribute, and other documents. Every 1,000 steps we replace these other documents by the wrong documents that the model itself ranks highest.
- **A gate.** After 1,000 and 2,000 steps we measure nDCG@10 on development questions of three BEIR collections. If the model lost more than 0.06 on average, the run stops itself.

We train a rank-16 LoRA adapter on the query and value projections with AdamW (learning rate 1e-4) for 6,000 steps. The model keeps its own pooling and its full embedding dimension. All settings are in `TrainConfig` in [`src/notlimit/train.py`](src/notlimit/train.py).

A step of 32 queries has about 800 documents, which does not fit in memory at once for an 8B model. Thus, we compute it in chunks with a gradient cache. If a step still runs out of memory on your GPU, lower `--tokens-per-chunk` (this changes the memory, not the result).

## What makes LIMIT difficult?

We also provide the controlled versions of LIMIT from the paper. They separate how many attributes a document has, how large the corpus is, and where the asked attribute stands in the document.

```bash
uv run notlimit controls --model qwen3-0.6b                 # add --adapter runs/qwen3-0.6b to see what training changes
```

This writes Recall@10 for 1, 2, 4, 8, 16, 32 and 45 attributes per document, each among 46, 1,000, 5,000, 25,000 and 50,000 documents, and by position of the asked attribute.

To compare a model with a simple reference, we use a random-vector model in which every attribute gets its own random vector. For this reference we can compute Recall@K exactly (`law.py`). For example, the following shows that about 872 dimensions are already enough for 0.80 Recall@10 on LIMIT:

```bash
uv run notlimit law --attributes 45 --documents 50000 --target 0.8 --dimension 872
```

## The attributes of the worlds

The worlds are built from 52,000 attributes that we provide with the code, namely 1,000 asked attributes for each of 52 worlds (40 for training, and world 52 as the held-out world). Examples are "Formula One Racing" and "Kabocha Squash". The candidates come from generated lists, Wikipedia topic lists and Wikidata labels, and we reviewed them before use. For every attribute we keep where it comes from.

Since the worlds must not leak anything from LIMIT, an attribute is only kept if it neither equals nor contains an attribute of LIMIT (up to singular or plural and a leading "the"). You can check this yourself, and you can run the same filter on a list of your own:

```bash
uv run notlimit vocabulary                                  # all 52,000 attributes against LIMIT
uv run notlimit vocabulary --filter my_attributes.txt       # one candidate per line; says what is dropped and why
```

The generator is seeded, so `notlimit worlds` writes the same worlds for everybody. It has two layouts. In the training worlds, every question has its own two relevant documents (2,000 relevant documents in total). In the held-out world, the relevant documents are 46 documents, as in LIMIT. We also write a second version of the held-out world with 2,000 relevant documents (`heldout-2k`), which shares the same questions.

## Synonyms

Our training only asks for attributes as they are written. To see what happens when the document uses another word, we evaluate on LIMIT-small-synonyms of the LIMIT paper, in which every attribute of the 46 documents is replaced by a synonym:

```bash
uv run notlimit evaluate --model qwen3-0.6b --sets limit-small,limit-small-synonyms
```

Some of these synonyms keep a word of the asked attribute ("Underwater Diving" for "Scuba Diving"), which a lexical model can still match. Thus, we also report the questions with and without such a shared word apart. We find that training helps much less here than on the written attributes, and for most models it does not help at all when no word is shared. So please do not expect this recipe to improve synonym matching.

We also provide our own synonyms for 1,067 attributes of LIMIT (`notlimit.evaluate.limit_synonyms()`). We wrote this map ourselves and it was not checked by annotators, so we do not use it for the main results.

## What is in here

| File | What it does |
|---|---|
| [`models.py`](src/notlimit/models.py) | the eleven models: how each one is loaded, prompted and pooled |
| [`data.py`](src/notlimit/data.py) | downloading and reading LIMIT, MS MARCO and BEIR |
| [`worlds.py`](src/notlimit/worlds.py) | the attributes, the filter against LIMIT, and the generator of the worlds |
| [`teacher.py`](src/notlimit/teacher.py) | the teacher for the MS MARCO queries |
| [`train.py`](src/notlimit/train.py) | mixed LoRA training |
| [`evaluate.py`](src/notlimit/evaluate.py) | Recall@k and nDCG@10 with exact search, the synonym split, and the development gate |
| [`controls.py`](src/notlimit/controls.py) | LIMIT by attribute count, corpus size and position |
| [`law.py`](src/notlimit/law.py) | the random-vector reference and effective width |
| [`cli.py`](src/notlimit/cli.py) | the `notlimit` command |

Four small files come with the code (`src/notlimit/assets`): the attributes of the generated worlds with their sources, the attributes that our own controls ask for (training leaves them out, as in the paper), our synonym map, and the weights of the small lexical head that the teacher uses.

Some things from the paper are not in here yet, namely the trained adapters, the candidate lists before review, the length control with filler sentences, and the second training variant that preserves more of the BEIR performance.

## Is this the code of the paper?

This repository is a cleaned-up version of our research code. To make sure it does the same, we checked the following:

- **Worlds.** The generator is seeded, and a test compares the files of training world 1 with the hashes of the world we trained on. They are identical byte for byte.
- **Reference model.** The tests check the numbers that the paper states for the random-vector reference (23.2 dimensions per attribute for 0.90 Recall@10, and 872 dimensions for 0.80 Recall@10 on LIMIT).
- **Training.** With the same small settings (30 steps, one world, re-mining every 10 steps), this code and our research trainer give the same loss at every logged step (1.0167 at the first step) and replace the same candidates when re-mining.
- **Evaluation.** For the base Qwen3-Embedding-0.6B, this code gives the Recall@10 of the paper on LIMIT (0.018) and on the held-out world (0.022). With the adapter of the paper it gives 0.3395 on LIMIT (0.3405 in our own run) and 0.387 on the held-out world (0.387). On the other sets and cut-offs the two agree within 0.004, which is what we see between two GPUs.
- **Controls.** With 45 attributes, the controls give the same numbers as in the paper. With fewer attributes they agree within 0.03. This is because the research code grouped the questions a bit differently in every run, whereas this code always builds the same 46 groups.

## Checks

We follow one code standard: `ruff` with every rule, `mypy --strict`, and tests that are written from a short description of the behaviour.

```bash
uv run ruff check && uv run ruff format --check && uv run mypy && uv run pytest
```

Two tests need LIMIT and are skipped until you ran `notlimit download`.

## Licence

The code is released under the Apache 2.0 licence. LIMIT, MS MARCO, the BEIR collections and the models have their own licences. Promptriever needs access to `meta-llama/Llama-3.1-8B-Instruct` on the Hugging Face hub.
