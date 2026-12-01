"""Run one lane of the full experiment (#16, #22, #30), paid, or show the run's status. Start the tool server first;
see docs/full-run.md.

Start the three lanes at the same time. OpenRouter rate-limits each model separately, so one lane per agent model
never waits on another model's limit:
    haiku   HotpotQA + LongSeal: baseline, verify_prompt, harness, flags_only, llm_verifier
    luna    HotpotQA + LongSeal: the same
    opus    HotpotQA only: baseline, verify_prompt, harness, llm_verifier

A lane runs its conditions one after another and stops at the first command that fails; rerunning it resumes.
llm_verifier goes last in every lane, which staggers the lanes' use of the shared Sol verifier.

Usage:
    python scripts/run_full.py haiku --dry-run   # print the commands only
    python scripts/run_full.py haiku
    python scripts/run_full.py status            # per model and condition: finished, failed attempts, cost
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from toolharness.agent.batch import episode_id_prefix, select_scenarios
from toolharness.data.scenario import FaultType
from toolharness.data.scenario import read_jsonl as read_scenarios
from toolharness.eval.trace import read_jsonl as read_episodes
from toolharness.eval.trace import trace_filename
from toolharness.llm.models import MAIN_RUN_DATASETS

RUN_ID = "full-1"
RUNS_DIR = Path("runs")
SCENARIO_FILES = {"hotpotqa": "data/scenarios/hotpotqa.jsonl", "longseal": "data/scenarios/longseal.jsonl"}
SKIPS = {"longseal": [("longseal", FaultType.CONTRADICTION)]}  # contradiction almost never fires on LongSeal

# lane -> (model, conditions in the order they run)
LANES = {
    "haiku": ("haiku-5.5", ["baseline", "verify_prompt", "harness", "flags_only", "llm_verifier"]),
    "luna": ("gpt-6-luna", ["baseline", "verify_prompt", "harness", "flags_only", "llm_verifier"]),
    "opus": ("opus-5.5", ["baseline", "verify_prompt", "harness", "llm_verifier"]),  # flags_only: cheap models only
}


def scenario_files(model: str) -> list[str]:
    """The scenario files a model runs; Opus runs HotpotQA only."""
    return [SCENARIO_FILES[dataset] for dataset in MAIN_RUN_DATASETS[model]]


def skips(model: str) -> list[tuple[str, FaultType]]:
    """The (dataset, fault) pairs left out of this model's datasets."""
    pairs = []
    for dataset in MAIN_RUN_DATASETS[model]:
        pairs += SKIPS.get(dataset, [])
    return pairs


def lane_commands(lane: str, python: str, run_id: str | None = None, server_url: str | None = None) -> list[list[str]]:
    """One batch command per condition in the lane, in run order."""
    if lane not in LANES:
        raise ValueError(f"unknown lane {lane!r}; choose from {', '.join(LANES)}")
    model, conditions = LANES[lane]

    commands = []
    for condition in conditions:
        command = [python, "-m", "toolharness.agent", "--run-id", run_id or RUN_ID, "--model", model, "--condition", condition]
        command += ["--scenarios", *scenario_files(model)]
        for dataset, fault in skips(model):
            command += ["--skip", f"{dataset}:{fault.value}"]
        if server_url:
            command += ["--server-url", server_url]
        commands.append(command)
    return commands


# Status

def pair_status(run_dir: Path, model: str, condition: str) -> dict:
    """For one model and condition: expected and finished episodes, the scenarios still missing,
    failed attempts, and the cost of the finished episodes."""
    expected = []
    for path in scenario_files(model):
        for scenario in select_scenarios(read_scenarios(path), None, None, skips(model)):
            expected.append(scenario.scenario_id)

    trace_path = run_dir / "traces" / trace_filename(model, condition)
    episodes = read_episodes(trace_path) if trace_path.exists() else []
    finished = {episode.scenario_id for episode in episodes}
    cost = sum(episode.totals.agent_cost_usd + episode.totals.verifier_cost_usd for episode in episodes)

    # errors.jsonl is shared by the whole run; count only this pair's rows
    failed = 0
    errors_path = run_dir / "errors.jsonl"
    if errors_path.exists():
        prefix = episode_id_prefix(run_dir.name, model, condition)
        for line in errors_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line)["episode_id"].startswith(prefix):
                failed += 1

    missing = [scenario_id for scenario_id in expected if scenario_id not in finished]
    return {"expected": len(expected), "finished": len(expected) - len(missing), "missing": missing, "failed": failed, "cost": cost}


def total_spent(run_dir: Path) -> tuple[float, int]:
    """Everything the run has spent so far, failed attempts included (from llm_usage.jsonl), and how many rows
    couldn't be read: before appends were locked, parallel lanes could overwrite each other's rows."""
    path = run_dir / "llm_usage.jsonl"
    if not path.exists():
        return 0.0, 0
    spent = 0.0
    unreadable = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            spent += json.loads(line).get("cost_usd") or 0.0
        except json.JSONDecodeError:
            unreadable += 1
    return spent, unreadable


def status_report(run_dir: Path) -> str:
    """A Markdown table per model and condition, the totals, and which pairs still have episodes left."""
    lines = [
        "| Model | Condition | Finished | Failed attempts | Cost of finished episodes |",
        "|---|---|---|---|---|",
    ]
    unfinished = []
    expected_total = finished_total = failed_total = 0
    cost_total = 0.0
    for model, conditions in LANES.values():
        for condition in conditions:
            status = pair_status(run_dir, model, condition)
            lines.append(f"| {model} | {condition} | {status['finished']}/{status['expected']} | {status['failed']} | ${status['cost']:.2f} |")
            expected_total += status["expected"]
            finished_total += status["finished"]
            failed_total += status["failed"]
            cost_total += status["cost"]
            # Name the scenarios only when a few are left, e.g. failures to list in the issue's summary
            missing = status["missing"]
            if len(missing) > 5:
                unfinished.append(f"- {model} {condition}: {len(missing)} left")
            elif missing:
                unfinished.append(f"- {model} {condition}: {', '.join(missing)}")

    lines.append(f"| **Total** | | {finished_total}/{expected_total} | {failed_total} | ${cost_total:.2f} |")
    spent, unreadable = total_spent(run_dir)
    spent_line = f"Spent so far, failed attempts included (llm_usage.jsonl): ${spent:.2f}"
    if unreadable:
        spent_line += f" ({unreadable} unreadable row{'s' if unreadable > 1 else ''} skipped)"
    lines += ["", spent_line]
    if unfinished:
        lines += ["", "Not finished:", *unfinished]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one lane of the full experiment, or show its status.")
    parser.add_argument("lane", choices=[*LANES, "status"])
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--run-id", default=RUN_ID)
    parser.add_argument("--server-url", help="tool server URL, if not the default http://127.0.0.1:8765/mcp")
    args = parser.parse_args(argv)

    if args.lane == "status":
        print(status_report(RUNS_DIR / args.run_id))
        return 0

    commands = lane_commands(args.lane, sys.executable, args.run_id, args.server_url)
    if args.dry_run:
        for command in commands:
            print(" ".join(command))
        return 0

    # Stop at the first command that fails, so problems are seen before more money is spent
    for command in commands:
        print("\n$ " + " ".join(command), flush=True)
        result = subprocess.run(command)
        if result.returncode != 0:
            print(f"Stopped: that command exited with code {result.returncode}. Rerun this lane to resume.")
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
