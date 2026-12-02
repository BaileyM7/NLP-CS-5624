import csv
import json

import pytest

from fakes import make_episode, write_run
from toolharness.eval import metrics
from toolharness.eval.judge import JudgeSummary


def record(
    question_id,
    condition,
    *,
    fault_type="silently_wrong",
    injected=True,
    detected=True,
    turns=2,
    recovered=True,
    false_alarms=(),
    correct=True,
    exact_match=True,
    f1=1.0,
    outcome="detected_recovered",
    agent_cost=0.01,
    verifier_cost=0.02,
    judge_cost=0.03,
):
    return {
        "question_id": question_id,
        "model": "haiku-5.5",
        "dataset": "hotpotqa",
        "fault_type": fault_type,
        "condition": condition,
        "fault_injected": injected,
        "detected": detected if injected else None,
        "turns_to_detection": turns if injected and detected else None,
        "recovered": recovered if injected else None,
        "false_alarm_turns": list(false_alarms),
        "answer_correct": correct,
        "exact_match": exact_match,
        "f1": f1,
        "outcome": outcome if injected else None,
        "agent_cost_usd": agent_cost,
        "verifier_cost_usd": verifier_cost,
        "judge_cost_usd": judge_cost,
        "total_cost_usd": agent_cost + verifier_cost + judge_cost,
    }


def metric_row(rows, metric, condition):
    return next(row for row in rows if row["metric"] == metric and row["condition"] == condition)


def test_metrics_use_spec_denominators_for_faults_and_false_alarms():
    rows = [
        record("q1", "harness", turns=2, false_alarms=()),
        record(
            "q2",
            "harness",
            detected=False,
            turns=None,
            recovered=False,
            correct=False,
            exact_match=False,
            f1=0.0,
            outcome="undetected_wrong",
            false_alarms=(3,),
        ),
        record(
            "q3",
            "harness",
            injected=False,
            detected=False,
            turns=None,
            recovered=False,
            outcome=None,
            false_alarms=(4,),
        ),
    ]

    assert metrics.estimate_metric(rows, "detection_rate") == metrics.Estimate(0.5, 1, 2)
    assert metrics.estimate_metric(rows, "mean_turns_to_detection") == metrics.Estimate(2.0, 2.0, 1)
    assert metrics.estimate_metric(rows, "recovery_success") == metrics.Estimate(1.0, 1, 1)
    assert metrics.estimate_metric(rows, "false_alarm_rate") == metrics.Estimate(2 / 3, 2, 3)
    assert metrics.estimate_metric(rows, "outcome_undetected_wrong_rate") == metrics.Estimate(0.5, 1, 2)


def test_metrics_include_baseline_deltas_and_headline_turn_reduction():
    rows = [
        record("q1", "baseline", turns=3),
        record("q2", "baseline", turns=5),
        record("q1", "harness", turns=1),
        record("q2", "harness", turns=3),
    ]

    output = metrics.build_metrics(rows, "run", replicates=100, seed=7)
    latency = metric_row(output, "mean_turns_to_detection", "harness")
    headline = next(row for row in output if row["metric"] == "headline_mean_turn_reduction")

    assert latency["value"] == 2.0
    assert latency["baseline_value"] == 4.0
    assert latency["delta_vs_baseline"] == -2.0
    assert latency["delta_ci95_low"] <= -2.0 <= latency["delta_ci95_high"]
    assert headline["value"] == 2.0
    assert headline["ci95_low"] <= 2.0 <= headline["ci95_high"]
    assert headline["metric_n"] == 1


def test_bootstrap_is_deterministic_and_cost_includes_all_roles():
    rows = [record(f"q{i}", "baseline", agent_cost=i / 100) for i in range(1, 5)]

    first = metrics.bootstrap_interval(rows, "agent_cost_usd", replicates=100, seed=17)
    second = metrics.bootstrap_interval(rows, "agent_cost_usd", replicates=100, seed=17)

    assert first == second
    assert metrics.estimate_metric(rows, "total_cost_usd").value == pytest.approx(0.075)


def test_longseal_answer_em_and_f1_are_not_applicable():
    rows = [
        {**record("q1", "baseline"), "dataset": "longseal", "exact_match": None, "f1": None},
    ]
    assert metrics.estimate_metric(rows, "answer_em") == metrics.Estimate(None, 0, 0)
    assert metrics.estimate_metric(rows, "answer_f1") == metrics.Estimate(None, None, 0)


def test_load_metric_records_requires_one_verdict_per_trace(tmp_path):
    episode = make_episode("haiku-5.5", "baseline", "hotpotqa", "none")
    run_dir = write_run(tmp_path / "run", [episode])
    (run_dir / "judge").mkdir()

    with pytest.raises(ValueError, match="lack verdicts"):
        metrics.load_metric_records(run_dir)


@pytest.mark.anyio
async def test_regeneration_judges_missing_episodes_before_writing_csv(tmp_path, monkeypatch):
    episode = make_episode("haiku-5.5", "baseline", "hotpotqa", "none")
    run_dir = write_run(tmp_path / "run", [episode])
    output = tmp_path / "results" / "metrics.csv"
    calls = []

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return None

    async def fake_judge_run(path, llm):
        calls.append((path, llm))
        verdict = {
            "episode_id": episode.episode_id,
            "model": episode.model,
            "dataset": episode.dataset,
            "condition": episode.condition,
            "fault_type": episode.fault_type.value,
            "fault_injected": False,
            "answer_correct": True,
            "exact_match": True,
            "f1": 1.0,
            "detected": None,
            "turns_to_detection": None,
            "recovered": None,
            "false_alarm_turns": [],
            "outcome": None,
            "judge_cost_usd": 0.03,
        }
        verdict_path = path / "judge" / "verdicts.jsonl"
        verdict_path.parent.mkdir(parents=True)
        verdict_path.write_text(json.dumps(verdict) + "\n", encoding="utf-8")
        return JudgeSummary(judged=1)

    monkeypatch.setattr(metrics, "OpenRouterClient", lambda **_kwargs: FakeClient())
    monkeypatch.setattr(metrics, "judge_run", fake_judge_run)

    judged, row_count = await metrics.regenerate_metrics(run_dir, output, replicates=20, seed=4)

    assert len(calls) == 1
    assert calls[0][0] == run_dir
    assert judged == 1
    assert row_count == len(metrics.METRICS) + 1
    with output.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert any(row["metric"] == "answer_accuracy" for row in csv_rows)
    assert any(row["metric"] == "headline_mean_turn_reduction" for row in csv_rows)
