"""Judge a run's remaining episodes and export aggregate metrics with bootstrap intervals.

Usage:
    python -m toolharness.eval.metrics --run-id full-1
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import random
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

from ..llm.client import LLMError, OpenRouterClient
from .judge import JudgeSettingsChanged, judge_run
from .pilot_report import load_run, read_rows

BOOTSTRAP_REPLICATES = 2000
CONFIDENCE_LEVEL = 0.95
BASELINE = "baseline"
HARNESS = "harness"
GROUP_FIELDS = ("model", "dataset", "fault_type", "condition")
OUTCOMES = (
    "detected_recovered",
    "detected_not_recovered",
    "undetected_correct",
    "undetected_wrong",
)
COST_METRICS = (
    "agent_cost_usd",
    "verifier_cost_usd",
    "judge_cost_usd",
    "total_cost_usd",
)
METRICS = (
    "answer_accuracy",
    "answer_em",
    "answer_f1",
    "detection_rate",
    "mean_turns_to_detection",
    "recovery_success",
    "false_alarm_rate",
    *(f"outcome_{outcome}_rate" for outcome in OUTCOMES),
    *COST_METRICS,
)
CSV_FIELDS = (
    "run_id",
    "model",
    "dataset",
    "fault_type",
    "condition",
    "metric",
    "value",
    "ci95_low",
    "ci95_high",
    "episode_count",
    "injected_count",
    "metric_n",
    "numerator",
    "denominator",
    "baseline_value",
    "delta_vs_baseline",
    "delta_ci95_low",
    "delta_ci95_high",
)


@dataclass(frozen=True)
class Estimate:
    value: float | None
    numerator: float | int | None
    denominator: int


def _ratio(records: Sequence[dict[str, Any]], eligible, success) -> Estimate:
    selected = [record for record in records if eligible(record)]
    numerator = sum(bool(success(record)) for record in selected)
    denominator = len(selected)
    value = numerator / denominator if denominator else None
    return Estimate(value, numerator, denominator)


def estimate_metric(records: Sequence[dict[str, Any]], metric: str) -> Estimate:
    """Calculate one metric and expose its numerator and denominator for the CSV."""
    if metric == "answer_accuracy":
        return _ratio(records, lambda _: True, lambda row: row["answer_correct"])
    if metric == "answer_em":
        return _ratio(
            records,
            lambda row: row.get("exact_match") is not None,
            lambda row: row["exact_match"],
        )
    if metric == "answer_f1":
        values = [float(row["f1"]) for row in records if row.get("f1") is not None]
    elif metric == "detection_rate":
        return _ratio(
            records,
            lambda row: row["fault_injected"],
            lambda row: row["detected"] is True,
        )
    elif metric == "mean_turns_to_detection":
        values = [
            float(row["turns_to_detection"])
            for row in records
            if row["fault_injected"] and row.get("turns_to_detection") is not None
        ]
    elif metric == "recovery_success":
        return _ratio(
            records,
            lambda row: row["fault_injected"] and row["detected"] is True,
            lambda row: row["recovered"] is True,
        )
    elif metric == "false_alarm_rate":
        return _ratio(records, lambda _: True, lambda row: bool(row["false_alarm_turns"]))
    elif metric.startswith("outcome_") and metric.endswith("_rate"):
        outcome = metric[len("outcome_") : -len("_rate")]
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome metric {metric!r}")
        return _ratio(
            records,
            lambda row: row["fault_injected"],
            lambda row: row["outcome"] == outcome,
        )
    elif metric in COST_METRICS:
        values = [float(row[metric]) for row in records]
    else:
        raise ValueError(f"unknown metric {metric!r}")

    denominator = len(values)
    numerator = sum(values)
    value = numerator / denominator if denominator else None
    return Estimate(value, numerator if denominator else None, denominator)


def _question_clusters(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        clusters[record["question_id"]].append(record)
    return dict(clusters)


def _seed(seed: int, *parts: str) -> int:
    payload = "\0".join((str(seed), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _percentile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _interval(values: Sequence[float]) -> tuple[float | None, float | None]:
    tail = (1 - CONFIDENCE_LEVEL) / 2
    return _percentile(values, tail), _percentile(values, 1 - tail)


def bootstrap_interval(
    records: Sequence[dict[str, Any]],
    metric: str,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = 0,
) -> tuple[float | None, float | None]:
    """Percentile CI from resampling question IDs, keeping episodes for a question together."""
    clusters = _question_clusters(records)
    question_ids = sorted(clusters)
    if not question_ids:
        return None, None

    rng = random.Random(seed)
    estimates = []
    for _ in range(replicates):
        sample_ids = [rng.choice(question_ids) for _ in question_ids]
        sample = [record for question_id in sample_ids for record in clusters[question_id]]
        value = estimate_metric(sample, metric).value
        if value is not None:
            estimates.append(value)
    return _interval(estimates)


def _bootstrap_difference(
    current: Sequence[dict[str, Any]],
    baseline: Sequence[dict[str, Any]],
    metric: str,
    replicates: int,
    seed: int,
) -> tuple[float | None, float | None, float | None]:
    """Paired question-cluster bootstrap for current minus baseline."""
    current_estimate = estimate_metric(current, metric).value
    baseline_estimate = estimate_metric(baseline, metric).value
    if current_estimate is None or baseline_estimate is None:
        return None, None, None

    current_clusters = _question_clusters(current)
    baseline_clusters = _question_clusters(baseline)
    question_ids = sorted(set(current_clusters) | set(baseline_clusters))
    if not question_ids:
        return None, None, None

    rng = random.Random(seed)
    differences = []
    for _ in range(replicates):
        sample_ids = [rng.choice(question_ids) for _ in question_ids]
        current_sample = [row for qid in sample_ids for row in current_clusters.get(qid, [])]
        baseline_sample = [row for qid in sample_ids for row in baseline_clusters.get(qid, [])]
        current_value = estimate_metric(current_sample, metric).value
        baseline_value = estimate_metric(baseline_sample, metric).value
        if current_value is not None and baseline_value is not None:
            differences.append(current_value - baseline_value)

    low, high = _interval(differences)
    return current_estimate - baseline_estimate, low, high


def _question_id(scenario_id: str, fault_type: str) -> str:
    suffix = f"-{fault_type}"
    if not scenario_id.endswith(suffix):
        raise ValueError(f"scenario ID {scenario_id!r} does not end in fault type {fault_type!r}")
    return scenario_id[: -len(suffix)]


def load_metric_records(run_dir: str | Path) -> list[dict[str, Any]]:
    """Join every finished trace to its judge verdict and fail if the judgment is incomplete."""
    run_dir = Path(run_dir)
    data = load_run(run_dir)
    if not data.gt_found:
        raise FileNotFoundError(f"no ground-truth log at {data.gt_path}; the judge needs it to know what was corrupted")

    episodes = {episode.episode_id: episode for episode in data.episodes}
    if len(episodes) != len(data.episodes):
        raise ValueError("duplicate episode IDs found in trace files")

    verdict_path = run_dir / "judge" / "verdicts.jsonl"
    verdicts = read_rows(verdict_path)
    by_id = {verdict["episode_id"]: verdict for verdict in verdicts}
    if len(by_id) != len(verdicts):
        raise ValueError(f"duplicate episode IDs found in {verdict_path}")

    missing = sorted(episodes.keys() - by_id.keys())
    extra = sorted(by_id.keys() - episodes.keys())
    if missing or extra:
        details = []
        if missing:
            details.append(f"{len(missing)} episodes lack verdicts (e.g. {missing[0]})")
        if extra:
            details.append(f"{len(extra)} verdicts have no trace (e.g. {extra[0]})")
        raise ValueError(f"incomplete or mismatched judge output in {run_dir}: {'; '.join(details)}")
    if not episodes:
        raise ValueError(f"no finished episodes found in {run_dir}")

    records = []
    for episode_id, episode in episodes.items():
        verdict = by_id[episode_id]
        expected = (episode.model, episode.dataset, episode.condition, episode.fault_type.value)
        actual = (
            verdict["model"],
            verdict["dataset"],
            verdict["condition"],
            verdict["fault_type"],
        )
        if actual != expected:
            raise ValueError(f"trace/judge metadata mismatch for {episode_id}: {expected!r} != {actual!r}")
        scenario_id = episode.scenario_id
        records.append(
            {
                **verdict,
                "scenario_id": scenario_id,
                "question_id": _question_id(scenario_id, episode.fault_type.value),
                "agent_cost_usd": episode.totals.agent_cost_usd,
                "verifier_cost_usd": episode.totals.verifier_cost_usd,
                "total_cost_usd": (
                    episode.totals.agent_cost_usd
                    + episode.totals.verifier_cost_usd
                    + verdict["judge_cost_usd"]
                ),
            }
        )
    return records


def _metric_row(
    run_id: str,
    group: tuple[str, str, str, str],
    metric: str,
    records: Sequence[dict[str, Any]],
    baseline_records: Sequence[dict[str, Any]] | None,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    model, dataset, fault_type, condition = group
    estimate = estimate_metric(records, metric)
    key = (run_id, model, dataset, fault_type, condition, metric)
    low, high = bootstrap_interval(records, metric, replicates, _seed(seed, *key, "value"))

    baseline_value = delta = delta_low = delta_high = None
    if baseline_records is not None:
        baseline_value = estimate_metric(baseline_records, metric).value
        if condition == BASELINE:
            delta = 0.0 if estimate.value is not None else None
            delta_low = delta_high = delta
        else:
            delta, delta_low, delta_high = _bootstrap_difference(
                records,
                baseline_records,
                metric,
                replicates,
                _seed(seed, *key, "delta"),
            )

    injected_count = sum(bool(record["fault_injected"]) for record in records)
    return {
        "run_id": run_id,
        "model": model,
        "dataset": dataset,
        "fault_type": fault_type,
        "condition": condition,
        "metric": metric,
        "value": estimate.value,
        "ci95_low": low,
        "ci95_high": high,
        "episode_count": len(records),
        "injected_count": injected_count,
        "metric_n": estimate.denominator,
        "numerator": estimate.numerator,
        "denominator": estimate.denominator,
        "baseline_value": baseline_value,
        "delta_vs_baseline": delta,
        "delta_ci95_low": delta_low,
        "delta_ci95_high": delta_high,
    }


def _headline_row(
    records_by_group: dict[tuple[str, str, str, str], list[dict[str, Any]]],
    run_id: str,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    pairs = []
    for (model, dataset, fault_type, condition), current in records_by_group.items():
        if condition != HARNESS:
            continue
        baseline = records_by_group.get((model, dataset, fault_type, BASELINE))
        if baseline is None:
            continue
        if (
            estimate_metric(current, "mean_turns_to_detection").value is not None
            and estimate_metric(baseline, "mean_turns_to_detection").value is not None
        ):
            pairs.append((model, dataset, fault_type, current, baseline))

    reductions = [
        estimate_metric(baseline, "mean_turns_to_detection").value
        - estimate_metric(current, "mean_turns_to_detection").value
        for _, _, _, current, baseline in pairs
    ]
    point = mean(reductions) if reductions else None

    rng = random.Random(_seed(seed, run_id, "headline"))
    bootstrap_values = []
    for _ in range(replicates):
        sampled_reductions = []
        for _, _, _, current, baseline in pairs:
            current_clusters = _question_clusters(current)
            baseline_clusters = _question_clusters(baseline)
            question_ids = sorted(set(current_clusters) | set(baseline_clusters))
            if not question_ids:
                continue
            sample_ids = [rng.choice(question_ids) for _ in question_ids]
            current_sample = [row for qid in sample_ids for row in current_clusters.get(qid, [])]
            baseline_sample = [row for qid in sample_ids for row in baseline_clusters.get(qid, [])]
            current_value = estimate_metric(current_sample, "mean_turns_to_detection").value
            baseline_value = estimate_metric(baseline_sample, "mean_turns_to_detection").value
            if current_value is not None and baseline_value is not None:
                sampled_reductions.append(baseline_value - current_value)
        if sampled_reductions:
            bootstrap_values.append(mean(sampled_reductions))

    low, high = _interval(bootstrap_values)
    return {
        "run_id": run_id,
        "model": "all",
        "dataset": "all",
        "fault_type": "all",
        "condition": "harness_vs_baseline",
        "metric": "headline_mean_turn_reduction",
        "value": point,
        "ci95_low": low,
        "ci95_high": high,
        "episode_count": None,
        "injected_count": None,
        "metric_n": len(pairs),
        "numerator": sum(reductions) if reductions else None,
        "denominator": len(reductions),
        "baseline_value": None,
        "delta_vs_baseline": None,
        "delta_ci95_low": None,
        "delta_ci95_high": None,
    }


def build_metrics(
    records: Sequence[dict[str, Any]],
    run_id: str,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Create long-form metric rows, baseline contrasts, and the headline reduction."""
    if replicates < 1:
        raise ValueError("bootstrap replicates must be at least 1")
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = tuple(record[field] for field in GROUP_FIELDS)
        grouped[key].append(record)
    grouped_records = dict(grouped)

    rows = []
    for group, group_records in sorted(grouped_records.items()):
        baseline_records = grouped_records.get((group[0], group[1], group[2], BASELINE))
        for metric in METRICS:
            rows.append(
                _metric_row(
                    run_id,
                    group,
                    metric,
                    group_records,
                    baseline_records,
                    replicates,
                    seed,
                )
            )
    rows.append(_headline_row(grouped_records, run_id, replicates, seed))
    return rows


def write_metrics_csv(rows: Sequence[dict[str, Any]], output: str | Path) -> None:
    """Atomically replace the metrics CSV so a failed write cannot leave a partial report."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


async def regenerate_metrics(
    run_dir: str | Path,
    output: str | Path,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = 0,
) -> tuple[int, int]:
    """Judge every unfinished episode in a run, then regenerate its aggregate metrics CSV."""
    run_dir = Path(run_dir)
    existing = load_metric_records_if_complete(run_dir)
    if existing is None:
        async with OpenRouterClient(usage_log=run_dir / "judge" / "llm_usage.jsonl") as llm:
            await judge_run(run_dir, llm)
    records = load_metric_records(run_dir)
    rows = build_metrics(records, run_dir.name, replicates, seed)
    write_metrics_csv(rows, output)
    return len(records), len(rows)


def load_metric_records_if_complete(run_dir: Path) -> list[dict[str, Any]] | None:
    """Return records if all traces already have verdicts, otherwise signal that judging is needed."""
    data = load_run(run_dir)
    if not data.gt_found:
        raise FileNotFoundError(f"no ground-truth log at {data.gt_path}; the judge needs it to know what was corrupted")
    verdict_path = run_dir / "judge" / "verdicts.jsonl"
    verdict_ids = {row["episode_id"] for row in read_rows(verdict_path)}
    episode_ids = {episode.episode_id for episode in data.episodes}
    if episode_ids == verdict_ids and episode_ids:
        return load_metric_records(run_dir)
    return None


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Judge all episodes in a run and export aggregate metrics.")
    parser.add_argument("--run-id", default="full-1", help="run folder under --runs-dir (default: full-1)")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="results/metrics.csv")
    parser.add_argument("--bootstrap-replicates", type=positive_int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=0, help="seed for deterministic bootstrap intervals")
    args = parser.parse_args(argv)

    run_dir = Path(args.runs_dir) / args.run_id
    try:
        judged, metric_rows = asyncio.run(
            regenerate_metrics(run_dir, args.out, args.bootstrap_replicates, args.seed)
        )
    except (FileNotFoundError, JudgeSettingsChanged, LLMError, OSError, ValueError) as error:
        print(error)
        return 2

    print(f"Judged {judged} episodes; wrote {metric_rows} metric rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
