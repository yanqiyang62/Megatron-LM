#!/usr/bin/env python3
"""Validate and simulate the machine-readable 340B pretraining data recipe."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

DEFAULT_RECIPE = Path(__file__).with_name("340b_data_recipe.json")


def _load_recipe(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        recipe = json.load(stream)
    _validate_recipe(recipe)
    return recipe


def _dataset_map(recipe: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {dataset["id"]: dataset for dataset in recipe["datasets"]}


def _validate_recipe(recipe: dict[str, Any]) -> None:
    dataset_ids = [dataset["id"] for dataset in recipe["datasets"]]
    if len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("dataset IDs must be unique")

    known_ids = set(dataset_ids)
    for profile_name, profile in recipe["profiles"].items():
        weights = profile["weights_percent"]
        unknown = set(weights) - known_ids
        if unknown:
            raise ValueError(f"profile {profile_name!r} has unknown datasets: {sorted(unknown)}")
        missing = known_ids - set(weights)
        if missing:
            raise ValueError(f"profile {profile_name!r} is missing datasets: {sorted(missing)}")
        if any(weight < 0 for weight in weights.values()):
            raise ValueError(f"profile {profile_name!r} contains a negative weight")
        total = sum(weights.values())
        if not math.isclose(total, 100.0, abs_tol=1e-9):
            raise ValueError(f"profile {profile_name!r} weights sum to {total}, not 100")
        if profile["train_tokens"] <= 0:
            raise ValueError(f"profile {profile_name!r} train_tokens must be positive")


def _get_profile(recipe: dict[str, Any], profile_name: str) -> dict[str, Any]:
    try:
        return recipe["profiles"][profile_name]
    except KeyError as error:
        choices = ", ".join(sorted(recipe["profiles"]))
        raise ValueError(f"unknown profile {profile_name!r}; choose one of: {choices}") from error


def _profile_values(recipe: dict[str, Any], profile_name: str) -> dict[str, int]:
    profile = _get_profile(recipe, profile_name)
    model = recipe["model"]
    train_tokens = int(profile["train_tokens"])
    sequence_length = int(model["sequence_length"])
    global_batch_size = int(model["global_batch_size"])
    train_samples = math.ceil(train_tokens / sequence_length)
    train_steps = math.ceil(train_samples / global_batch_size)
    return {
        "train_tokens": train_tokens,
        "train_samples": train_samples,
        "train_steps": train_steps,
        "warmup_samples": math.ceil(train_samples * 0.01),
    }


def _format_count(value: float) -> str:
    for divisor, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= divisor:
            return f"{value / divisor:.3g}{suffix}"
    return f"{value:.0f}"


def _summary(recipe: dict[str, Any], profile_name: str) -> None:
    profile = _get_profile(recipe, profile_name)
    datasets = _dataset_map(recipe)
    values = _profile_values(recipe, profile_name)
    parameters = recipe["model"]["parameters"]
    token_parameter_ratio = values["train_tokens"] / parameters

    print(f"recipe: {recipe['name']}")
    print(f"profile: {profile_name} — {profile['description']}")
    print(
        f"budget: {_format_count(values['train_tokens'])} tokens, "
        f"{values['train_samples']:,} sequences, {values['train_steps']:,} optimizer steps, "
        f"{token_parameter_ratio:.2f} tokens/parameter"
    )
    print()
    print(f"{'dataset':30} {'weight':>8} {'target':>10} {'epochs*':>9}  access")
    print("-" * 88)
    for dataset_id, weight in profile["weights_percent"].items():
        dataset = datasets[dataset_id]
        target_tokens = values["train_tokens"] * weight / 100.0
        available = dataset["estimated_available_tokens"]
        epochs = "unknown" if available is None else f"{target_tokens / available:.2f}x"
        print(
            f"{dataset_id:30} {weight:7.2f}% {_format_count(target_tokens):>10} "
            f"{epochs:>9}  {dataset['access']}"
        )
    print(
        "\n* epochs is only a planning ratio when an approximate source-token count is available."
    )


def _megatron_blend(
    recipe: dict[str, Any], profile_name: str, data_root: Path, check_files: bool
) -> None:
    profile = _get_profile(recipe, profile_name)
    datasets = _dataset_map(recipe)
    missing_files: list[Path] = []
    output_tokens: list[str] = []

    for dataset_id, weight in profile["weights_percent"].items():
        if weight == 0:
            continue
        prefix = data_root / datasets[dataset_id]["megatron_prefix"]
        if check_files:
            for suffix in (".bin", ".idx"):
                candidate = Path(f"{prefix}{suffix}")
                if not candidate.is_file():
                    missing_files.append(candidate)
        output_tokens.extend((f"{weight:g}", str(prefix)))

    if missing_files:
        formatted = "\n".join(f"- {path}" for path in missing_files)
        raise ValueError(f"missing Megatron indexed-dataset files:\n{formatted}")
    print("\n".join(output_tokens))


def _write_simulation(
    recipe: dict[str, Any], profile_name: str, records: int, seed: int, output: Path | None
) -> None:
    if records <= 0:
        raise ValueError("records must be positive")
    profile = _get_profile(recipe, profile_name)
    dataset_ids = list(profile["weights_percent"])
    weights = list(profile["weights_percent"].values())
    rng = random.Random(seed)
    selected = rng.choices(dataset_ids, weights=weights, k=records)
    sequence_length = recipe["model"]["sequence_length"]

    stream: TextIO
    should_close = output is not None
    stream = output.open("w", encoding="utf-8") if output is not None else sys.stdout
    try:
        for sample_id, dataset_id in enumerate(selected):
            row = {
                "sample_id": sample_id,
                "dataset": dataset_id,
                "sequence_length": sequence_length,
                "profile": profile_name,
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        if should_close:
            stream.close()

    counts = Counter(selected)
    destination = str(output) if output is not None else "stdout"
    print(f"simulated {records:,} records to {destination} with seed={seed}", file=sys.stderr)
    for dataset_id in dataset_ids:
        count = counts[dataset_id]
        print(f"  {dataset_id:30} {count:8d}  {count / records:7.3%}", file=sys.stderr)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate", help="validate recipe structure and weights")

    summary = subparsers.add_parser("summary", help="show token allocation by dataset")
    summary.add_argument("--profile", default="legacy_300b")

    value = subparsers.add_parser("value", help="print one integer profile value")
    value.add_argument("--profile", default="legacy_300b")
    value.add_argument(
        "--field",
        required=True,
        choices=("train_tokens", "train_samples", "train_steps", "warmup_samples"),
    )

    blend = subparsers.add_parser(
        "megatron-blend", help="emit alternating weight/prefix tokens, one per line"
    )
    blend.add_argument("--profile", default="legacy_300b")
    blend.add_argument("--data-root", type=Path, required=True)
    blend.add_argument("--check-files", action="store_true")

    simulate = subparsers.add_parser("simulate", help="write a simulated source-selection JSONL")
    simulate.add_argument("--profile", default="legacy_300b")
    simulate.add_argument("--records", type=int, default=1000)
    simulate.add_argument("--seed", type=int, default=1234)
    simulate.add_argument("--output", type=Path)
    return parser


def main() -> None:
    """Run the data-recipe simulator CLI."""

    args = _build_parser().parse_args()
    try:
        recipe = _load_recipe(args.recipe)
        if args.command == "validate":
            print(
                f"recipe valid: {len(recipe['datasets'])} datasets, "
                f"{len(recipe['profiles'])} profiles"
            )
        elif args.command == "summary":
            _summary(recipe, args.profile)
        elif args.command == "value":
            print(_profile_values(recipe, args.profile)[args.field])
        elif args.command == "megatron-blend":
            _megatron_blend(recipe, args.profile, args.data_root, args.check_files)
        elif args.command == "simulate":
            _write_simulation(recipe, args.profile, args.records, args.seed, args.output)
    except (KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    main()
