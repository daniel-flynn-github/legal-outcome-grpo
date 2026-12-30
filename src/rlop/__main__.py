"""Command line interface: python -m rlop <command>"""

import argparse
import json
from pathlib import Path

from rlop.datasets import (
    SPLITS,
    chronological_split,
    load_split,
    prepare_human,
    prepare_machine,
    read_jsonl,
    save_splits,
    write_jsonl,
)


def prepare(args) -> None:
    if args.source == "human":
        df = prepare_human(json.loads(args.judgments.read_text(encoding="utf-8")))
    else:
        df = prepare_machine(read_jsonl(args.judgments), {tuple(pair) for pair in args.not_duplicates})
    splits = chronological_split(df)
    save_splits(splits, args.output)
    for split, part in splits.items():
        print(split, len(part), part["Target"].value_counts().to_dict())


def extract(args) -> None:
    from rlop.enrichment.extract import extract_references

    # Load the model once for all the splits.
    judgments = {split: load_split(args.dataset, split)["Combined"].tolist() for split in SPLITS}
    references = extract_references(sum(judgments.values(), []), args.model)
    for split in SPLITS:
        count = len(judgments[split])
        write_jsonl(references[:count], args.output / f"{split}.jsonl")
        references = references[count:]


def enrich(args) -> None:
    from rlop.enrichment.enrich import enrich_records
    from rlop.enrichment.summarise import linkup_search

    # Enrich all the splits together, so that each law and precedent is only looked up once.
    splits = {split: load_split(args.dataset, split) for split in SPLITS}
    references = [found for split in SPLITS for found in read_jsonl(args.references / f"{split}.jsonl")]
    records = [record for df in splits.values() for record in df["Input"]]
    enriched = iter(enrich_records(records, references, linkup_search()))
    for df in splits.values():
        df["Input"] = [next(enriched) for _ in range(len(df))]
    save_splits(splits, args.output)


def train(args) -> None:
    from rlop.train import TrainConfig, train

    train(TrainConfig.from_yaml(args.config))


def predict(args) -> None:
    from rlop.evaluation.generate import openai_generator, predict, vllm_generator

    df = load_split(args.dataset, args.split)
    generate = openai_generator(args.model) if args.openai else vllm_generator(args.model)
    results = predict(df["Input"].tolist(), df["Target"].tolist(), generate, args.runs, not args.no_reprompt)
    write_jsonl(results, args.output)


def score(args) -> None:
    from rlop.evaluation.metrics import markdown_table

    print(markdown_table({path.stem: read_jsonl(path) for path in args.predictions}))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rlop")
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(function, help):
        sub = commands.add_parser(function.__name__, help=help)
        sub.set_defaults(run=function)
        return sub

    sub = command(prepare, "turn annotated judgments into train, validation and test case records")
    sub.add_argument("source", choices=["human", "machine"])
    sub.add_argument("judgments", type=Path, help="JSON array (human) or JSON lines (machine)")
    sub.add_argument("output", type=Path)
    sub.add_argument(
        "--not-duplicates", nargs=2, type=int, action="append", default=[], metavar=("ROW", "ROW"),
        help="a pair of rows that look alike but are different cases (machine only)",
    )  # fmt: skip

    sub = command(extract, "list the laws and precedents each judgment mentions (GPU)")
    sub.add_argument("dataset", type=Path)
    sub.add_argument("output", type=Path)
    sub.add_argument("--model", default="casperhansen/llama-3.3-70b-instruct-awq")

    sub = command(enrich, "add summaries of those laws and precedents to the case records (Linkup API)")
    sub.add_argument("dataset", type=Path)
    sub.add_argument("references", type=Path)
    sub.add_argument("output", type=Path)

    sub = command(train, "fine-tune a model with GRPO (GPU)")
    sub.add_argument("config", type=Path)

    sub = command(predict, "sample predictions from a model (GPU or OpenAI API)")
    sub.add_argument("dataset", type=Path)
    sub.add_argument("model")
    sub.add_argument("output", type=Path)
    sub.add_argument("--openai", action="store_true", help="MODEL is an OpenAI model")
    sub.add_argument("--split", default="validation", choices=SPLITS)
    sub.add_argument("--runs", type=int, default=10)
    sub.add_argument("--no-reprompt", action="store_true", help="keep answers that are not a valid outcome")

    sub = command(score, "print a table of metrics")
    sub.add_argument("predictions", type=Path, nargs="+")

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
