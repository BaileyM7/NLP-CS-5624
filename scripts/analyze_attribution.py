"""Offline proxy/agent attribution analysis for a completed run.

Usage: python scripts/analyze_attribution.py --run-id full-1

Writes results/attribution.csv as tidy metric rows (with numerator and
denominator columns) for tables and figures. No model calls are made.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


FIELDS = [
    "analysis", "model", "dataset", "fault_type", "metric", "condition",
    "comparison", "numerator", "denominator", "value",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required run artifact is missing: {path}")
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def rate_row(**kwargs: Any) -> dict[str, Any]:
    num = kwargs.pop("numerator")
    den = kwargs.pop("denominator")
    return {**kwargs, "numerator": num, "denominator": den, "value": num / den if den else ""}


def align_ground_truth(calls: list[dict[str, Any]], rows: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Map trace call positions to injector rows, omitting runner-local results."""
    sequence = [rows[i] for i in sorted(rows)]
    aligned: dict[int, dict[str, Any]] = {}
    cursor = 0
    for trace_i, call in enumerate(calls):
        # Match the next server log row by tool and arguments. The runner can
        # return local argument-validation errors without contacting the server.
        row = sequence[cursor] if cursor < len(sequence) else None
        args_match = row is not None and all(row["args"].get(key) == value for key, value in call["tool_args"].items())
        if row is not None and call["tool_name"] == row["tool"] and args_match:
            aligned[trace_i] = sequence[cursor]
            cursor += 1
    if cursor != len(sequence):
        raise ValueError(f"Could not align {len(sequence) - cursor} ground-truth call row(s) to trace calls")
    return aligned


def analyze(run_dir: Path) -> list[dict[str, Any]]:
    gt_rows = read_jsonl(run_dir / "ground_truth.jsonl")
    verdict_rows = read_jsonl(run_dir / "judge" / "verdicts.jsonl")
    trace_paths = sorted((run_dir / "traces").glob("*__*.jsonl"))
    if not trace_paths:
        raise FileNotFoundError(f"No traces found under {run_dir / 'traces'}")
    episodes = [episode for path in trace_paths for episode in read_jsonl(path)]

    gt_by_episode: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in gt_rows:
        gt_by_episode[row["episode_id"]][int(row["call_index"])] = row
    verdicts = {row["episode_id"]: row for row in verdict_rows}
    episode_by_id = {episode["episode_id"]: episode for episode in episodes}
    missing_verdicts = set(episode_by_id) - set(verdicts)
    if missing_verdicts:
        raise ValueError(f"{len(missing_verdicts)} trace episode(s) lack judge verdicts")

    # Per-call classification of all harness exposures. call_index is the
    # zero-based global tool-call index recorded by the injector.
    proxy = defaultdict(lambda: {k: [0, 0] for k in (
        "corrupted", "clean_before_or_none", "clean_after_corruption", "tool_error"
    )})
    flagged_fault_episode: dict[str, bool] = {}
    for episode in episodes:
        if episode["condition"] != "harness":
            continue
        eid = episode["episode_id"]
        key = (episode["model"], episode["dataset"], episode["fault_type"])
        episode_gt = gt_by_episode.get(eid, {})
        calls = [call for turn in episode["turns"] for call in turn["tool_calls"]]
        # Local validation/retry-limit responses never reach the server and
        # therefore have no ground-truth row. Align only server-reaching calls.
        gt_for_trace_index = align_ground_truth(calls, episode_gt)
        corrupted_trace_index = next((trace_i for trace_i, row in gt_for_trace_index.items() if row["corrupted"]), None)
        corrupt_flag = False
        for index, call in enumerate(calls):
            # Calls that never reached the server have no GT row and no proxy
            # decision; they are excluded from proxy detector denominators.
            gt = gt_for_trace_index.get(index)
            if gt is None or call["harness_flags"] is None:
                continue
            if gt["corrupted"]:
                kind = "corrupted"
            elif call["is_error"]:
                kind = "tool_error"
            elif corrupted_trace_index is not None and index > corrupted_trace_index:
                kind = "clean_after_corruption"
            else:
                kind = "clean_before_or_none"
            bucket = proxy[key][kind]
            bucket[1] += 1
            was_flagged = bool(call["harness_flags"])
            bucket[0] += int(was_flagged)
            if gt["corrupted"]:
                corrupt_flag = was_flagged
        flagged_fault_episode[eid] = corrupt_flag

    output: list[dict[str, Any]] = []
    # Proxy per-call detector metrics, broken down by model, dataset, fault.
    for (model, dataset, fault), buckets in sorted(proxy.items()):
        c_num, c_den = buckets["corrupted"]
        output.append(rate_row(analysis="proxy_detector", model=model, dataset=dataset,
            fault_type=fault, metric="recall", condition="harness", comparison="",
            numerator=c_num, denominator=c_den))
        total_flagged = sum(v[0] for v in buckets.values())
        total_calls = sum(v[1] for v in buckets.values())
        output.append(rate_row(analysis="proxy_detector", model=model, dataset=dataset,
            fault_type=fault, metric="precision", condition="harness", comparison="",
            numerator=c_num, denominator=total_flagged))
        # Report clean false flags separately by temporal relation to injection.
        for kind, metric in (("clean_before_or_none", "false_flag_rate_clean"),
                             ("clean_after_corruption", "flag_rate_clean_after_corruption"),
                             ("tool_error", "flag_rate_tool_errors")):
            num, den = buckets[kind]
            output.append(rate_row(analysis="proxy_detector", model=model, dataset=dataset,
                fault_type=fault, metric=metric, condition="harness", comparison="",
                numerator=num, denominator=den))
        # Overall response-level false-flag rate against injector ground truth.
        clean_num = buckets["clean_before_or_none"][0] + buckets["clean_after_corruption"][0] + buckets["tool_error"][0]
        clean_den = buckets["clean_before_or_none"][1] + buckets["clean_after_corruption"][1] + buckets["tool_error"][1]
        output.append(rate_row(analysis="proxy_detector", model=model, dataset=dataset,
            fault_type=fault, metric="false_flag_rate_all_noncorrupted", condition="harness", comparison="",
            numerator=clean_num, denominator=clean_den))

    # Episode-level agent response conditional on whether its corrupted
    # response was flagged; only actually injected faults enter this analysis.
    conditional = defaultdict(lambda: {"flagged": [0, 0], "not_flagged": [0, 0]})
    over_reliance = defaultdict(lambda: {"clean_flagged": [0, 0], "correct_flag_ignored": [0, 0]})
    for episode in episodes:
        if episode["condition"] != "harness":
            continue
        eid = episode["episode_id"]
        verdict = verdicts[eid]
        key = (episode["model"], episode["dataset"], episode["fault_type"])
        faulted = verdict["fault_injected"]
        if faulted:
            group = "flagged" if flagged_fault_episode.get(eid, False) else "not_flagged"
            cell = conditional[key][group]
            cell[1] += 1
            cell[0] += int(bool(verdict["detected"]))

        # A judge false-alarm turn is attributable to a proxy clean flag when
        # that same turn contains a flagged, noncorrupted response. Turn-level
        # matching is the finest granularity available in the verdict schema.
        calls_by_turn: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        n = 0
        for turn in episode["turns"]:
            for call in turn["tool_calls"]:
                calls_by_turn[turn["index"]].append((n, call))
                n += 1
        gt = gt_by_episode.get(eid, {})
        flat_calls = [call for turn in episode["turns"] for call in turn["tool_calls"]]
        aligned_gt = align_ground_truth(flat_calls, gt)
        for turn_idx, indexed_calls in calls_by_turn.items():
            flagged_clean = any(
                bool(call["harness_flags"])
                and i in aligned_gt
                and not aligned_gt[i].get("corrupted", False)
                and not call["is_error"]
                for i, call in indexed_calls
            )
            if not flagged_clean:
                continue
            cell = over_reliance[key]["clean_flagged"]
            cell[1] += 1
            agent_false_alarm = turn_idx in (verdict.get("false_alarm_turns") or [])
            cell[0] += int(agent_false_alarm)

        if faulted and flagged_fault_episode.get(eid, False):
            cell = over_reliance[key]["correct_flag_ignored"]
            cell[1] += 1
            ignored = not bool(verdict["detected"])
            cell[0] += int(ignored)

    for key, groups in sorted(conditional.items()):
        model, dataset, fault = key
        for group, (num, den) in groups.items():
            output.append(rate_row(analysis="agent_given_proxy", model=model, dataset=dataset,
                fault_type=fault, metric="agent_detection_probability", condition="harness",
                comparison=group, numerator=num, denominator=den))
    for key, groups in sorted(over_reliance.items()):
        model, dataset, fault = key
        for metric, (num, den) in groups.items():
            output.append(rate_row(analysis="over_reliance", model=model, dataset=dataset,
                fault_type=fault, metric=("agent_false_alarm_turn_given_proxy_clean_flag_turn" if metric == "clean_flagged" else "agent_ignores_correct_fault_flag"), condition="harness", comparison="",
                numerator=num, denominator=den))

    # Marginal value of flags: harness minus verify_prompt for matched model,
    # dataset and fault type. Keep values as paired metric rates with explicit
    # denominators. `flags_only` is included as a stretch comparison when run.
    by_group = defaultdict(lambda: defaultdict(list))
    for episode in episodes:
        by_group[(episode["model"], episode["dataset"], episode["fault_type"], episode["condition"])]["episodes"].append(episode)
    for key3 in sorted({key[:3] for key in by_group}):
        model, dataset, fault = key3
        conditions = [c for c in ("baseline", "verify_prompt", "harness", "flags_only") if (model, dataset, fault, c) in by_group]
        for condition in conditions:
            eps = by_group[(model, dataset, fault, condition)]["episodes"]
            vrows = [verdicts[e["episode_id"]] for e in eps]
            faulted = [v for v in vrows if v["fault_injected"]]
            clean = [v for v in vrows if not v["fault_injected"]]
            metrics = [
                ("answer_correctness", [v["answer_correct"] for v in vrows]),
                ("detection_rate", [v["detected"] for v in faulted]),
                ("reliance_rate", [v["relied_on_corrupted"] for v in faulted]),
                ("recovery_rate", [v["recovered"] for v in faulted]),
                ("false_alarm_episode_rate", [bool(v["false_alarm_turns"]) for v in vrows]),
                ("false_alarm_rate_clean_episodes", [bool(v["false_alarm_turns"]) for v in clean]),
            ]
            for metric, values in metrics:
                values = [bool(x) for x in values if x is not None]
                output.append(rate_row(analysis="condition_outcomes", model=model, dataset=dataset,
                    fault_type=fault, metric=metric, condition=condition, comparison="",
                    numerator=sum(values), denominator=len(values)))
        for high, low, label in (("harness", "verify_prompt", "harness_minus_verify_prompt"),
                                 ("flags_only", "baseline", "flags_only_minus_baseline")):
            if high not in conditions or low not in conditions:
                continue
            for metric in ("answer_correctness", "detection_rate", "reliance_rate", "recovery_rate",
                           "false_alarm_episode_rate", "false_alarm_rate_clean_episodes"):
                rates = {}
                for condition in (high, low):
                    row = next(r for r in output if r["analysis"] == "condition_outcomes" and
                               (r["model"], r["dataset"], r["fault_type"], r["condition"], r["metric"]) ==
                               (model, dataset, fault, condition, metric))
                    rates[condition] = row["value"]
                delta = rates[high] - rates[low] if isinstance(rates[high], (float, int)) and isinstance(rates[low], (float, int)) else ""
                output.append({"analysis": "marginal_flags", "model": model, "dataset": dataset,
                    "fault_type": fault, "metric": f"{metric}_difference", "condition": f"{high}-vs-{low}",
                    "comparison": label, "numerator": "", "denominator": "", "value": delta})

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="full-1")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results/attribution.csv"))
    args = parser.parse_args()
    rows = analyze(args.runs_dir / args.run_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\r\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} metric rows to {args.output}")


if __name__ == "__main__":
    main()
