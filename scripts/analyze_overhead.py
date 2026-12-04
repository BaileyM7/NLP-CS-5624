"""Generate per-condition resource overhead and performance data.

Usage: python scripts/analyze_overhead.py --run-id full-1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from toolharness.eval.overhead import overhead_rows
from toolharness.eval.trace import read_jsonl

FIELDS = [
    "model", "condition", "dataset", "episodes", "faulted_episodes",
    "agent_input_tokens_per_episode", "agent_output_tokens_per_episode", "agent_total_tokens_per_episode",
    "verifier_input_tokens_per_episode", "verifier_output_tokens_per_episode", "verifier_total_tokens_per_episode",
    "agent_cost_usd_per_episode", "verifier_cost_usd_per_episode", "total_cost_usd_per_episode",
    "wall_clock_seconds_per_episode", "wall_clock_seconds_per_turn_amortized", "agent_api_latency_ms_per_turn",
    "turns_per_episode", "extra_turns_vs_baseline", "mean_proxy_check_latency_ms_per_response",
    "proxy_check_latency_ms_per_episode", "detection_rate", "detection_denominator",
    "detection_gain_vs_baseline", "answer_correctness_rate", "answer_denominator",
    "answer_correctness_gain_vs_baseline", "incremental_cost_usd_per_episode_vs_baseline",
    "cost_per_additional_detected_fault_usd",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="full-1")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results/overhead.csv"))
    args = parser.parse_args()
    run_dir = args.runs_dir / args.run_id
    trace_dir = run_dir / "traces"
    if not trace_dir.is_dir():
        raise FileNotFoundError(f"No trace directory at {trace_dir}")
    episodes = [episode for path in sorted(trace_dir.glob("*.jsonl")) for episode in read_jsonl(path)]
    verdict_path = run_dir / "judge" / "verdicts.jsonl"
    if not verdict_path.is_file():
        raise FileNotFoundError(f"Required judged outcomes are missing: {verdict_path}")
    with verdict_path.open(encoding="utf-8") as stream:
        verdicts = {row["episode_id"]: row for row in (json.loads(line) for line in stream if line.strip())}
    missing = {episode.episode_id for episode in episodes} - set(verdicts)
    if missing:
        raise ValueError(f"{len(missing)} episode(s) do not have judge verdicts")
    rows = overhead_rows(episodes, verdicts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} model/condition/dataset rows to {args.output}")


if __name__ == "__main__":
    main()
