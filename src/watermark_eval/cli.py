"""Command-line interface for the watermarking experiment."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from watermark_eval.config import ExperimentConfig
from watermark_eval.experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser. Defaults live in ``ExperimentConfig``; flags override them."""
    parser = argparse.ArgumentParser(
        prog="watermark-eval",
        description=(
            "Measure how SynthID and Kirchenbauer watermarking perturbs LLM-generated "
            "text, and whether the Kirchenbauer watermark is detectable."
        ),
    )
    parser.add_argument(
        "--model",
        dest="model_name",
        help="HF model to generate with (default: Qwen/Qwen2.5-1.5B-Instruct)",
    )
    parser.add_argument(
        "--n-questions",
        type=int,
        help="number of dataset questions to elaborate (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="base random seed; question i uses seed + i (default: 42)",
    )
    parser.add_argument(
        "--control-seed-offset",
        type=int,
        help=(
            "seed offset for the unwatermarked control run, so it is an independent "
            "sample rather than a replay of the baseline (default: 100000)"
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="maximum new tokens per generation (default: 256)",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        help="device for generation (default: auto)",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        type=Path,
        help="output CSV path (default: results.csv)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, validate the experiment config, and run the experiment.

    Returns the process exit code: 0 on success; argument and validation errors
    exit via ``parser.error`` (exit code 2).
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides = {key: value for key, value in vars(args).items() if value is not None}
    try:
        config = ExperimentConfig(**overrides)
    except ValidationError as error:
        parser.error(str(error))

    run_experiment(config)
    return 0
