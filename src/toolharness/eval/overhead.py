"""Per-condition resource overhead alongside judged performance outcomes."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

from .trace import Episode


def overhead_rows(episodes: list[Episode], verdicts: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate trace resources and judged outcomes by model/condition/dataset."""
    groups: dict[tuple[str, str, str], list[Episode]] = defaultdict(list)
    for episode in episodes:
        groups[(episode.model, episode.condition, episode.dataset)].append(episode)

    values: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, group in groups.items():
        vs = [verdicts[e.episode_id] for e in group if e.episode_id in verdicts]
        faulted = [v for v in vs if v.get("fault_injected")]
        detection_den = len(faulted)
        detection_rate = (sum(bool(v.get("detected")) for v in faulted) / detection_den) if detection_den else None
        answer_rate = (sum(bool(v.get("answer_correct")) for v in vs) / len(vs)) if vs else None
        num_turns = sum(len(e.turns) for e in group)
        episode_latency_s = mean(e.totals.latency_ms for e in group) / 1000
        total_cost = mean(e.totals.agent_cost_usd + e.totals.verifier_cost_usd for e in group)
        agent_input = mean(e.totals.agent_tokens.input_tokens for e in group)
        agent_output = mean(e.totals.agent_tokens.output_tokens for e in group)
        verifier_input = mean(e.totals.verifier_tokens.input_tokens for e in group)
        verifier_output = mean(e.totals.verifier_tokens.output_tokens for e in group)
        turns_per_episode = num_turns / len(group)
        turn_api_latencies = [turn.totals.latency_ms for e in group for turn in e.turns]
        proxy_latencies = [call.proxy_latency_ms for e in group for turn in e.turns for call in turn.tool_calls
                           if call.proxy_latency_ms is not None]
        proxy_episode_totals = [sum(call.proxy_latency_ms or 0.0 for turn in e.turns for call in turn.tool_calls)
                                for e in group]
        values[key] = {
            "episodes": len(group),
            "faulted_episodes": detection_den,
            "agent_input_tokens_per_episode": agent_input,
            "agent_output_tokens_per_episode": agent_output,
            "agent_total_tokens_per_episode": agent_input + agent_output,
            "verifier_input_tokens_per_episode": verifier_input,
            "verifier_output_tokens_per_episode": verifier_output,
            "verifier_total_tokens_per_episode": verifier_input + verifier_output,
            "total_cost_usd_per_episode": total_cost,
            "agent_cost_usd_per_episode": mean(e.totals.agent_cost_usd for e in group),
            "verifier_cost_usd_per_episode": mean(e.totals.verifier_cost_usd for e in group),
            "wall_clock_seconds_per_episode": episode_latency_s,
            "wall_clock_seconds_per_turn_amortized": episode_latency_s / turns_per_episode if turns_per_episode else None,
            "agent_api_latency_ms_per_turn": mean(turn_api_latencies) if turn_api_latencies else None,
            "turns_per_episode": turns_per_episode,
            "mean_proxy_check_latency_ms_per_response": mean(proxy_latencies) if proxy_latencies else None,
            "proxy_check_latency_ms_per_episode": mean(proxy_episode_totals),
            "detection_rate": detection_rate,
            "answer_correctness_rate": answer_rate,
            "detection_denominator": detection_den,
            "answer_denominator": len(vs),
        }

    result = []
    for key, row in sorted(values.items()):
        model, condition, dataset = key
        base = values.get((model, "baseline", dataset))
        turns_delta = row["turns_per_episode"] - base["turns_per_episode"] if base else None
        detection_delta = (row["detection_rate"] - base["detection_rate"]
                           if base and row["detection_rate"] is not None and base["detection_rate"] is not None else None)
        correctness_delta = (row["answer_correctness_rate"] - base["answer_correctness_rate"]
                             if base and row["answer_correctness_rate"] is not None and base["answer_correctness_rate"] is not None else None)
        cost_delta = row["total_cost_usd_per_episode"] - base["total_cost_usd_per_episode"] if base else None
        result.append({
            "model": model,
            "condition": condition,
            "dataset": dataset,
            **row,
            "extra_turns_vs_baseline": turns_delta,
            "detection_gain_vs_baseline": detection_delta,
            "answer_correctness_gain_vs_baseline": correctness_delta,
            "incremental_cost_usd_per_episode_vs_baseline": cost_delta,
            "cost_per_additional_detected_fault_usd": (cost_delta / detection_delta
                if cost_delta is not None and detection_delta is not None and detection_delta > 0 else None),
        })
    return result


def overhead_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Compact report table: detection and answer gains beside the added resources."""
    lines = [
        "## Performance gains and overhead",
        "Means are per episode. Detection uses injected-fault episodes only; answer correctness uses judged episodes. "
        "Wall-clock per turn is episode elapsed time divided by turns; API latency is the mean model-call latency. "
        "Proxy latency is measured per response and includes only calls where the proxy ran.",
        "| Model | Condition | Dataset | Detected | Detection gain vs baseline (pp) | Answer correct | Correctness gain vs baseline (pp) | Agent tokens in/out | Verifier tokens in/out | Total cost/episode | Wall-clock s/episode | Wall-clock s/turn (amortized) | API ms/turn | Proxy ms/response | Extra turns | Cost per added detection |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def percentage_points(value: float | None) -> str:
        return "—" if value is None else f"{value * 100:+.1f} pp"
    for row in rows:
        detected = (f"{round(row['detection_rate'] * row['detection_denominator'])}/"
                    f"{row['detection_denominator']} ({row['detection_rate']:.0%})"
                    if row["detection_rate"] is not None else "—")
        correct = (f"{round(row['answer_correctness_rate'] * row['answer_denominator'])}/"
                   f"{row['answer_denominator']} ({row['answer_correctness_rate']:.0%})"
                   if row["answer_correctness_rate"] is not None else "—")
        proxy = row["mean_proxy_check_latency_ms_per_response"]
        cells = [
            row["model"], row["condition"], row["dataset"], detected,
            percentage_points(row["detection_gain_vs_baseline"]), correct,
            percentage_points(row["answer_correctness_gain_vs_baseline"]),
            f"{row['agent_input_tokens_per_episode']:.0f}/{row['agent_output_tokens_per_episode']:.0f}",
            f"{row['verifier_input_tokens_per_episode']:.0f}/{row['verifier_output_tokens_per_episode']:.0f}",
            f"${row['total_cost_usd_per_episode']:.5f}",
            f"{row['wall_clock_seconds_per_episode']:.2f}", f"{row['wall_clock_seconds_per_turn_amortized']:.2f}",
            f"{row['agent_api_latency_ms_per_turn']:.0f}" if row["agent_api_latency_ms_per_turn"] is not None else "—",
            f"{proxy:.3f}" if proxy is not None else "—",
            f"{row['extra_turns_vs_baseline']:+.2f}" if row["extra_turns_vs_baseline"] is not None else "—",
            f"${row['cost_per_additional_detected_fault_usd']:.5f}" if row["cost_per_additional_detected_fault_usd"] is not None else "—",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
