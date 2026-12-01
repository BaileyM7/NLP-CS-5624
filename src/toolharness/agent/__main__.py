"""Run a batch of agent episodes against the running tool server.

Usage:
    python -m toolharness.agent --run-id pilot-1 --model haiku-5.5 --condition baseline \
        --scenarios data/scenarios/hotpotqa.jsonl --questions 5 --faults none hard_failure malformed
    python -m toolharness.agent ... --scenarios data/scenarios/hotpotqa.jsonl data/scenarios/longseal.jsonl \
        --skip longseal:contradiction
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import get_args

from ..data.scenario import Dataset, FaultType
from ..eval.trace import Condition
from ..llm.client import AccountError, LLMError, OpenRouterClient
from ..llm.models import MODELS
from .batch import (
    DEFAULT_SERVER_URL,
    BatchConfig,
    BatchSummary,
    ManifestMismatch,
    check_server,
    default_concurrency,
    health_url,
    run_batch,
)
from .prompts import ConditionNotReady, require_ready


def parse_skip(value: str) -> tuple[str, FaultType]:
    """A DATASET:FAULT pair for --skip, e.g. "longseal:contradiction"."""
    dataset, _, fault = value.partition(":")
    if dataset not in get_args(Dataset) or fault not in [f.value for f in FaultType]:
        raise argparse.ArgumentTypeError(
            f"expected DATASET:FAULT with a dataset from {', '.join(get_args(Dataset))} and a fault type, got {value!r}"
        )
    return dataset, FaultType(fault)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run agent episodes for one model and condition.")
    parser.add_argument("--run-id", required=True, help="names the folder runs/<run-id>/")
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--condition", required=True, choices=list(get_args(Condition)))
    parser.add_argument("--scenarios", required=True, nargs="+", type=Path, help="scenario JSONL files")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--questions", type=int, help="only the first N questions of each scenario file")
    parser.add_argument("--faults", nargs="+", choices=[fault.value for fault in FaultType], help="only these fault types")
    parser.add_argument("--seed", type=int, default=0, help="fault-injector seed")
    parser.add_argument(
        "--concurrency", type=int,
        help="episodes run at the same time (default: 1 for Opus, GPT models and llm_verifier, else 4)",
    )
    parser.add_argument(
        "--skip", action="append", type=parse_skip, default=[], metavar="DATASET:FAULT",
        help="leave out one fault type on one dataset, e.g. longseal:contradiction (repeatable)",
    )
    return parser.parse_args(argv)


async def run(config: BatchConfig) -> BatchSummary:
    async with OpenRouterClient(usage_log=config.run_dir / "llm_usage.jsonl") as llm:
        return await run_batch(config, llm)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        require_ready(args.condition)
    except ConditionNotReady as error:
        print(error)
        return 2
    if not check_server(args.server_url):
        print(f"Tool server not reachable at {health_url(args.server_url)}. Start it first (see docs/tool-server.md).")
        return 2

    config = BatchConfig(
        run_id=args.run_id,
        model=args.model,
        condition=args.condition,
        scenario_files=args.scenarios,
        server_url=args.server_url,
        questions=args.questions,
        faults=[FaultType(value) for value in args.faults] if args.faults else None,
        seed=args.seed,
        concurrency=args.concurrency or default_concurrency(args.model, args.condition),
        skip=args.skip,
    )
    try:
        summary = asyncio.run(run(config))
    except AccountError as error:
        print(f"OpenRouter refused the account ({error}). Top up or raise the key's limit, then rerun the same command.")
        return 2
    except (ManifestMismatch, LLMError) as error:
        print(error)
        return 2

    print(f"ran {summary.ran}, skipped {summary.skipped} (already done), errored {summary.errored}")
    print("stop reasons: " + ", ".join(f"{reason} {count}" for reason, count in summary.stop_reasons.most_common()))
    print(f"agent cost ${summary.cost_usd:.5f}")
    if config.condition == "llm_verifier":
        print(f"verifier cost ${summary.verifier_cost_usd:.5f}")
    if summary.errored:
        print(f"Errors are in {config.run_dir / 'errors.jsonl'}. Rerun the same command to retry failed episodes.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
