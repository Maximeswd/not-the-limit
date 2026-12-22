"""Command line: download the data, build the worlds, train an adapter, and evaluate it.

notlimit download                      LIMIT, MS MARCO triplets and the five BEIR collections
notlimit worlds                        the 40 training worlds and the held-out world
notlimit train --model qwen3-0.6b --output runs/qwen3-0.6b
notlimit evaluate --model qwen3-0.6b --adapter runs/qwen3-0.6b
notlimit controls --model qwen3-0.6b   LIMIT with fewer attributes, smaller corpora, and by position
notlimit law --attributes 45           what the random-vector reference needs
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from notlimit import law
from notlimit.data import BEIR_SETS, LIMIT_SETS
from notlimit.models import MODELS

EVALUATION_SETS = ("limit", "heldout", *BEIR_SETS)
DOWNLOADS = (*LIMIT_SETS, "msmarco", *BEIR_SETS)
QUICK_STEPS = 30


def names(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="notlimit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = top.add_subparsers(dest="command", required=True)
    models = [spec.name for spec in MODELS]

    def with_data(command: argparse.ArgumentParser) -> None:
        command.add_argument("--data", type=Path, default=Path("data"), help="data folder (default: data)")

    def with_model(command: argparse.ArgumentParser) -> None:
        command.add_argument("--model", required=True, choices=models)
        command.add_argument("--device", default="cuda")

    download = commands.add_parser("download", help="fetch the public datasets")
    with_data(download)
    download.add_argument("--sets", type=names, default=DOWNLOADS, help="comma-separated; default: all")

    worlds = commands.add_parser("worlds", help="generate the training worlds and the held-out world")
    with_data(worlds)
    worlds.add_argument("--train-worlds", type=int, default=40)

    train = commands.add_parser("train", help="train a LoRA adapter with the mixed recipe")
    with_data(train)
    with_model(train)
    train.add_argument("--output", type=Path, required=True, help="folder for the adapter (must not exist)")
    train.add_argument("--steps", type=int, default=6000)
    train.add_argument("--tokens-per-chunk", type=int, default=None, help="lower this when a step runs out of memory")
    train.add_argument("--quick", action="store_true", help="a test of the whole code in a few minutes, not a real run")

    evaluate = commands.add_parser("evaluate", help="Recall@k on LIMIT-like sets and nDCG@10 on BEIR")
    with_data(evaluate)
    with_model(evaluate)
    evaluate.add_argument(
        "--adapter", type=Path, default=None, help="a trained adapter; without it the base model is scored"
    )
    evaluate.add_argument("--sets", type=names, default=EVALUATION_SETS, help="comma-separated")
    evaluate.add_argument("--output", type=Path, default=None, help="write the scores to this JSON file")

    controls = commands.add_parser("controls", help="LIMIT by attribute count, corpus size and attribute position")
    with_data(controls)
    with_model(controls)
    controls.add_argument("--adapter", type=Path, default=None)
    controls.add_argument("--output", type=Path, default=Path("controls.json"))

    vocabulary = commands.add_parser(
        "vocabulary", help="check the attributes of the worlds against LIMIT, or filter your own"
    )
    with_data(vocabulary)
    vocabulary.add_argument(
        "--filter", type=Path, default=None, help="a text file with one candidate attribute per line"
    )

    reference = commands.add_parser("law", help="the random-vector reference")
    reference.add_argument("--attributes", type=int, default=45)
    reference.add_argument("--documents", type=int, default=50_000)
    reference.add_argument("--cutoff", type=int, default=10)
    reference.add_argument("--target", type=float, default=0.9, help="target Recall@cutoff")
    reference.add_argument("--dimension", type=int, default=None, help="also print the recall at this dimension")
    return top


def run_law(args: argparse.Namespace) -> None:
    needed = law.required_dimension(args.attributes, args.documents, args.cutoff, args.target)
    print(f"dimension for Recall@{args.cutoff} of {args.target}: about {needed:.0f} (Equation 1)")
    if args.dimension is not None:
        recall = law.reference_recall(args.attributes, args.dimension, args.documents, args.cutoff)
        print(f"Recall@{args.cutoff} at {args.dimension} dimensions: {recall:.3f} (exact form)")


def run_download(args: argparse.Namespace) -> None:
    from notlimit.data import download  # noqa: PLC0415  (torch and the hub are loaded only where needed)

    download(args.data, args.sets)


def run_vocabulary(args: argparse.Namespace) -> None:
    from notlimit.worlds import Verdict, check_vocabulary, filter_attributes  # noqa: PLC0415

    if args.filter is None:
        print("attributes of the generated worlds against LIMIT:", check_vocabulary(args.data / "limit"))
        return
    for judged in filter_attributes(args.filter.read_text(encoding="utf-8").splitlines(), args.data / "limit"):
        note = "" if judged.verdict is Verdict.KEPT else f"\t# dropped: {judged.verdict.value}"
        print(f"{judged.attribute}{note}")


def run_worlds(args: argparse.Namespace) -> None:
    from notlimit.worlds import build  # noqa: PLC0415

    build(args.data, args.train_worlds)


def run_train(args: argparse.Namespace) -> None:
    from notlimit.train import TrainConfig, train  # noqa: PLC0415

    config = TrainConfig(
        args.model, args.data, args.output, steps=args.steps, tokens_per_chunk=args.tokens_per_chunk, device=args.device
    )
    if args.quick:
        config = replace(
            config,
            steps=QUICK_STEPS,
            train_worlds=1,
            queries_per_world=60,
            marco_queries=300,
            marco_triplets=3000,
            remine_every=10,
            remine_pool=500,
            gate_steps=(),
            log_every=10,
        )
    train(config)


def run_evaluate(args: argparse.Namespace) -> None:
    from notlimit.evaluate import evaluate, save_scores  # noqa: PLC0415

    scores = evaluate(args.model, args.data, args.sets, args.adapter, args.device)
    if args.output is not None:
        save_scores(scores, args.output)


def run_controls(args: argparse.Namespace) -> None:
    from notlimit.controls import controls  # noqa: PLC0415

    controls(args.model, args.data, args.adapter, args.output, args.device)


COMMANDS = {
    "law": run_law,
    "download": run_download,
    "vocabulary": run_vocabulary,
    "worlds": run_worlds,
    "train": run_train,
    "evaluate": run_evaluate,
    "controls": run_controls,
}


def main() -> None:
    args = parser().parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
