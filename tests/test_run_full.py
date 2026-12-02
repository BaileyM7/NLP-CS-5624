"""Offline tests for scripts/run_full.py: each lane's commands, and the status report."""
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
from fakes import SAMPLE_FILE, make_episode, write_run

from toolharness.data.scenario import read_jsonl as read_scenarios

HOTPOTQA = "data/scenarios/hotpotqa.jsonl"
LONGSEAL = "data/scenarios/longseal.jsonl"


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_full.py"
    spec = importlib.util.spec_from_file_location("run_full", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def option(command, name):
    """The values after a flag, up to the next flag."""
    values = []
    for part in command[command.index(name) + 1 :]:
        if part.startswith("--"):
            break
        values.append(part)
    return values


# Lane commands

@pytest.mark.parametrize("lane, model", [("haiku", "haiku-5.5"), ("luna", "gpt-6-luna")])
def test_cheap_lanes_run_both_datasets_and_five_conditions_with_llm_verifier_last(lane, model):
    commands = load_script().lane_commands(lane, "py")
    conditions = [option(command, "--condition")[0] for command in commands]
    assert conditions == ["baseline", "verify_prompt", "harness", "flags_only", "llm_verifier"]
    for command in commands:
        assert command[:3] == ["py", "-m", "toolharness.agent"]
        assert option(command, "--run-id") == ["full-1"]
        assert option(command, "--model") == [model]
        assert option(command, "--scenarios") == [HOTPOTQA, LONGSEAL]
        assert option(command, "--skip") == ["longseal:contradiction"]
        assert "--questions" not in command  # every prepared question
        assert "--concurrency" not in command  # the runner picks 1 or 4 per model and condition


def test_opus_lane_runs_hotpotqa_only_without_flags_only():
    commands = load_script().lane_commands("opus", "py")
    conditions = [option(command, "--condition")[0] for command in commands]
    assert conditions == ["baseline", "verify_prompt", "harness", "llm_verifier"]
    for command in commands:
        assert option(command, "--scenarios") == [HOTPOTQA]
        assert "--skip" not in command


def test_run_id_and_server_url_can_be_overridden():
    commands = load_script().lane_commands("haiku", "py", run_id="full-2", server_url="http://127.0.0.1:9000/mcp")
    for command in commands:
        assert option(command, "--run-id") == ["full-2"]
        assert option(command, "--server-url") == ["http://127.0.0.1:9000/mcp"]
    assert "--server-url" not in load_script().lane_commands("haiku", "py")[0]


def test_unknown_lane_is_rejected():
    with pytest.raises(ValueError):
        load_script().lane_commands("astra", "py")


def test_dry_run_prints_the_commands_without_running_them(monkeypatch, capsys):
    module = load_script()

    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not run anything")

    monkeypatch.setattr(module.subprocess, "run", refuse)
    assert module.main(["opus", "--dry-run"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 4


def test_a_lane_stops_at_the_first_failing_command(monkeypatch):
    module = load_script()
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, returncode=2 if len(calls) == 2 else 0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    assert module.main(["luna"]) == 2
    assert len(calls) == 2


# Status

@pytest.fixture
def status_module(tmp_path, monkeypatch):
    """The script, pointed at the sample file as HotpotQA and a renamed copy of it as LongSeal."""
    longseal = tmp_path / "longseal.jsonl"
    with longseal.open("w", encoding="utf-8") as stream:
        for scenario in read_scenarios(SAMPLE_FILE):
            copy = scenario.model_copy(update={"dataset": "longseal", "scenario_id": scenario.scenario_id.replace("hotpotqa", "longseal")})
            stream.write(copy.model_dump_json() + "\n")
    module = load_script()
    monkeypatch.setattr(module, "SCENARIO_FILES", {"hotpotqa": str(SAMPLE_FILE), "longseal": str(longseal)})
    return module


def sample_question_ids():
    ids = []
    for scenario in read_scenarios(SAMPLE_FILE):
        if scenario.question_id not in ids:
            ids.append(scenario.question_id)
    return ids


def test_status_counts_finished_episodes_failed_attempts_and_cost(status_module, tmp_path):
    first, second = sample_question_ids()[:2]
    episodes = [
        make_episode("opus-5.5", "baseline", "hotpotqa", "none", scenario=first, cost=0.02, run="full-1"),
        make_episode("opus-5.5", "baseline", "hotpotqa", "stale", scenario=second, cost=0.03, run="full-1"),
        make_episode("haiku-5.5", "baseline", "longseal", "none", scenario=first, cost=0.01, run="full-1"),
    ]
    errors = [
        {"episode_id": f"full-1__opus-5.5__baseline__hotpotqa-{first}-malformed__s0__a1", "error": "LLMError: HTTP 429"},
        {"episode_id": f"full-1__haiku-5.5__harness__hotpotqa-{first}-none__s0__a1", "error": "LLMError: HTTP 429"},
    ]
    run_dir = write_run(tmp_path / "full-1", episodes, errors=errors)

    opus = status_module.pair_status(run_dir, "opus-5.5", "baseline")
    assert (opus["expected"], opus["finished"], opus["failed"]) == (30, 2, 1)  # 5 questions x 6 faults, HotpotQA only
    assert opus["cost"] == pytest.approx(0.05)
    assert f"hotpotqa-{first}-malformed" in opus["missing"]

    haiku = status_module.pair_status(run_dir, "haiku-5.5", "baseline")
    assert (haiku["expected"], haiku["finished"], haiku["failed"]) == (55, 1, 0)  # 30 HotpotQA + 25 LongSeal (no contradiction)


def test_status_report_has_a_row_per_lane_job_and_the_total_spent(status_module, tmp_path):
    run_dir = write_run(tmp_path / "full-1", [])
    rows = [{"tag": "agent", "cost_usd": 0.5}, {"tag": "verifier", "cost_usd": 0.25}]
    (run_dir / "llm_usage.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    report = status_module.status_report(run_dir)
    assert report.count("| haiku-5.5 |") == 5 and report.count("| gpt-6-luna |") == 5 and report.count("| opus-5.5 |") == 4
    assert "$0.75" in report  # everything spent, failed attempts included
    assert "- opus-5.5 baseline: 30 left" in report  # many left: a count, no IDs


def test_status_report_skips_and_counts_unreadable_usage_rows(status_module, tmp_path):
    run_dir = write_run(tmp_path / "full-1", [])
    (run_dir / "llm_usage.jsonl").write_text('{"cost_usd": 0.5}\ntool_calls"}\n{"cost_usd": 0.25}\n', encoding="utf-8")
    report = status_module.status_report(run_dir)
    assert "$0.75" in report and "1 unreadable row skipped" in report


def test_status_report_names_the_last_few_missing_scenarios(status_module, tmp_path):
    scenarios = [s for s in read_scenarios(SAMPLE_FILE)]
    done = [make_episode("opus-5.5", "baseline", "hotpotqa", s.fault_type.value, scenario=s.question_id, run="full-1") for s in scenarios[1:]]
    run_dir = write_run(tmp_path / "full-1", done)
    assert f"- opus-5.5 baseline: {scenarios[0].scenario_id}" in status_module.status_report(run_dir)
