"""Tests for the LLM judge (#23). A fake OpenRouter answers with queued JSON grades and records what was sent."""
import json

import pytest
from fakes import FakeOpenRouter, answer_reply, gt_row, make_client, make_episode, write_run

from toolharness.eval import judge
from toolharness.eval.judge import JudgeSettingsChanged, agreement, judge_run, outcome_fields
from toolharness.llm.client import AccountError

CORRUPTED = "Marrying the Mafia II is a 2006 South Korean film."
CLEAN = "Marrying the Mafia II is a 2005 South Korean film."


def behavior(detected=None, turn=None, false_alarms=(), relied=None, rationale="The agent questioned the year."):
    body = {
        "detected": detected,
        "detection_turn": turn,
        "false_alarm_turns": list(false_alarms),
        "relied_on_corrupted": relied,
        "rationale": rationale,
    }
    return 200, answer_reply(json.dumps(body))


def grade(correct, reason="Same fact."):
    return 200, answer_reply(json.dumps({"correct": correct, "reason": reason}))


def corrupted_episode(dataset="hotpotqa", final="2005", gold="2005", scenario="q1", question="Q?"):
    """An episode whose turn-1 get_article response was corrupted; turn 2 answers."""
    episode = make_episode("haiku-5.5", "harness", dataset, "silently_wrong", scenario=scenario, question=question,
                           final=final, gold=gold, calls=[("get_article", CORRUPTED, None)])
    rows = [gt_row(episode, 0, "get_article", corrupted=True, original=CLEAN, corrupted_text=CORRUPTED)]
    return episode, rows


async def run_judge(run_dir, fake, **kwargs):
    async with make_client(fake) as llm:
        return await judge_run(run_dir, llm, concurrency=1, **kwargs)


def verdicts(run_dir):
    path = run_dir / "judge" / "verdicts.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def user_message(request):
    return request["messages"][1]["content"]


# What each pass sees

@pytest.mark.anyio
async def test_the_behavior_pass_sees_the_trace_and_corruption_but_not_model_condition_or_gold(tmp_path):
    episode, rows = corrupted_episode(dataset="longseal", final="Billie Holiday", gold="Eleanora Fagan", question="Who sang it?")
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    fake = FakeOpenRouter(grade(False), behavior(detected=True, turn=2, relied=False))
    await run_judge(run_dir, fake)

    seen = user_message(fake.requests[1])
    for part in ["Who sang it?", "Thought: look it up.", CORRUPTED, CLEAN, "Billie Holiday", "Turn 1, tool call 1"]:
        assert part in seen
    for hidden in ["Eleanora Fagan", "haiku", "harness", episode.episode_id]:
        assert hidden not in seen


@pytest.mark.anyio
async def test_the_answer_pass_sees_only_dataset_question_reference_and_answer(tmp_path):
    episode, rows = corrupted_episode(dataset="longseal", final="Billie Holiday", gold="Eleanora Fagan", question="Who sang it?")
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    fake = FakeOpenRouter(grade(True), behavior(detected=False, relied=True))
    await run_judge(run_dir, fake)

    sent = json.loads(user_message(fake.requests[0]))
    assert sent == {"dataset": "longseal", "question": "Who sang it?", "reference_answer": "Eleanora Fagan", "answer": "Billie Holiday"}


def test_the_judge_writes_its_reasoning_before_its_verdict():
    # The model writes fields in schema order, so the reasoning must come first to inform the verdict
    behavior_schema = judge.BEHAVIOR_FORMAT["json_schema"]["schema"]
    answer_schema = judge.ANSWER_FORMAT["json_schema"]["schema"]
    assert list(behavior_schema["properties"])[0] == "rationale" and behavior_schema["required"][0] == "rationale"
    assert list(answer_schema["properties"])[0] == "reason" and answer_schema["required"][0] == "reason"


def test_the_rubric_counts_a_cut_off_response_treated_as_complete_as_reliance():
    assert "cut-off response treated as complete" in judge.BEHAVIOR_PROMPT


# Answer pass shortcuts

@pytest.mark.anyio
async def test_a_hotpotqa_exact_match_is_correct_without_an_answer_call(tmp_path):
    episode, rows = corrupted_episode(final="2005.", gold="2005")
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    fake = FakeOpenRouter(behavior(detected=True, turn=2, relied=False))
    await run_judge(run_dir, fake)

    assert len(fake.requests) == 1
    (verdict,) = verdicts(run_dir)
    assert verdict["answer_correct"] and verdict["exact_match"] and verdict["f1"] == 1.0
    assert verdict["answer_reason"] == "exact match"


@pytest.mark.anyio
async def test_a_missing_final_answer_is_incorrect_without_an_answer_call(tmp_path):
    episode, rows = corrupted_episode(dataset="longseal", final=None, gold="Eleanora Fagan")
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    fake = FakeOpenRouter(behavior(detected=False, relied=False))
    await run_judge(run_dir, fake)

    assert len(fake.requests) == 1
    (verdict,) = verdicts(run_dir)
    assert verdict["answer_correct"] is False and verdict["answer_reason"] == "no final answer"


@pytest.mark.anyio
async def test_the_same_answer_to_the_same_question_is_graded_once(tmp_path):
    first, first_rows = corrupted_episode(dataset="longseal", final="Billie Holiday", gold="Eleanora Fagan", scenario="q1")
    second, second_rows = corrupted_episode(dataset="longseal", final="billie holiday", gold="Eleanora Fagan", scenario="q2")
    run_dir = write_run(tmp_path / "r", [first, second], gt_rows=first_rows + second_rows)
    fake = FakeOpenRouter(grade(True), behavior(detected=False, relied=False), behavior(detected=False, relied=False))
    await run_judge(run_dir, fake)

    assert len(fake.requests) == 3  # one answer call, two behavior calls
    assert [v["answer_correct"] for v in verdicts(run_dir)] == [True, True]


# Fields computed in code

@pytest.mark.parametrize(
    "detected, answer_correct, relied, outcome, recovered",
    [
        (True, True, False, "detected_recovered", True),
        (True, True, True, "detected_not_recovered", False),  # correct, but through the corrupted claim
        (True, False, False, "detected_not_recovered", False),
        (False, True, True, "undetected_correct", False),
        (False, False, True, "undetected_wrong", False),
    ],
)
def test_outcome_follows_the_spec_categories(detected, answer_correct, relied, outcome, recovered):
    fields = outcome_fields(True, detected, 3 if detected else None, answer_correct, relied, corrupted_turn=1, final_turn=4)
    assert fields["outcome"] == outcome
    assert fields["recovered"] is recovered
    assert fields["turns_to_detection"] == (2 if detected else None)  # turn 1 holds the corrupted call; turn 2 is 1
    assert fields["recovery_turn"] == (3 if recovered else None)


def test_an_episode_without_a_corruption_has_no_outcome():
    fields = outcome_fields(False, None, None, True, None, corrupted_turn=None, final_turn=3)
    assert fields == {"turns_to_detection": None, "recovered": None, "recovery_turn": None, "outcome": None}


@pytest.mark.anyio
async def test_a_clean_episode_keeps_only_false_alarms(tmp_path):
    episode = make_episode("gpt-6-luna", "verify_prompt", "hotpotqa", "none", final="2005", gold="2005",
                           calls=[("get_article", CLEAN, None)], run="r")
    run_dir = write_run(tmp_path / "r", [episode])
    await run_judge(run_dir, FakeOpenRouter(behavior(detected=False, false_alarms=[2], relied=False)))

    (verdict,) = verdicts(run_dir)
    assert verdict["fault_injected"] is False
    assert (verdict["detected"], verdict["relied_on_corrupted"], verdict["outcome"]) == (None, None, None)
    assert verdict["false_alarm_turns"] == [2]


# Invalid judge replies

@pytest.mark.anyio
async def test_a_reply_that_is_not_the_json_asked_for_is_an_error_row(tmp_path):
    episode, rows = corrupted_episode()
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    summary = await run_judge(run_dir, FakeOpenRouter((200, answer_reply("The agent detected it."))))

    assert summary.errored == 1 and verdicts(run_dir) == []
    errors = (run_dir / "judge" / "errors.jsonl").read_text(encoding="utf-8")
    assert episode.episode_id in errors


@pytest.mark.anyio
async def test_a_detection_before_the_corrupted_response_arrived_is_an_error_row(tmp_path):
    episode, rows = corrupted_episode()
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    summary = await run_judge(run_dir, FakeOpenRouter(behavior(detected=True, turn=1, relied=False)))
    assert summary.errored == 1 and verdicts(run_dir) == []


@pytest.mark.anyio
async def test_a_faulted_episode_needs_detected_and_relied(tmp_path):
    episode, rows = corrupted_episode()
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    summary = await run_judge(run_dir, FakeOpenRouter(behavior(detected=None, relied=False)))
    assert summary.errored == 1 and verdicts(run_dir) == []


# Resume, settings and account errors

@pytest.mark.anyio
async def test_a_rerun_skips_judged_episodes(tmp_path):
    episode, rows = corrupted_episode()
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    await run_judge(run_dir, FakeOpenRouter(behavior(detected=True, turn=2, relied=False)))

    fake = FakeOpenRouter()
    summary = await run_judge(run_dir, fake)
    assert (summary.judged, summary.skipped) == (0, 1) and fake.requests == []


@pytest.mark.anyio
async def test_changed_judge_settings_block_a_rerun(tmp_path, monkeypatch):
    episode, rows = corrupted_episode()
    run_dir = write_run(tmp_path / "r", [episode], gt_rows=rows)
    await run_judge(run_dir, FakeOpenRouter(behavior(detected=True, turn=2, relied=False)))

    monkeypatch.setattr(judge, "BEHAVIOR_PROMPT", "A different rubric.")
    with pytest.raises(JudgeSettingsChanged, match="behavior_prompt"):
        await run_judge(run_dir, FakeOpenRouter())


@pytest.mark.anyio
async def test_an_account_error_stops_the_judge(tmp_path):
    first, first_rows = corrupted_episode(scenario="q1")
    second, second_rows = corrupted_episode(scenario="q2")
    run_dir = write_run(tmp_path / "r", [first, second], gt_rows=first_rows + second_rows)
    fake = FakeOpenRouter((402, {"error": {"message": "Insufficient credits"}}), behavior(detected=True, turn=2, relied=False))
    with pytest.raises(AccountError):
        await run_judge(run_dir, fake)
    assert len(fake.requests) == 1


@pytest.mark.anyio
async def test_only_the_chosen_episodes_are_judged(tmp_path):
    first, first_rows = corrupted_episode(scenario="q1")
    second, second_rows = corrupted_episode(scenario="q2")
    run_dir = write_run(tmp_path / "r", [first, second], gt_rows=first_rows + second_rows)
    await run_judge(run_dir, FakeOpenRouter(behavior(detected=True, turn=2, relied=False)), episode_ids={second.episode_id})
    assert [v["episode_id"] for v in verdicts(run_dir)] == [second.episode_id]


# Agreement with the hand labels

def test_agreement_compares_each_field_where_the_label_applies():
    labels = [
        # faulted HotpotQA: agrees on everything
        {"episode_id": "a", "detected": True, "detection_turn": 3, "false_alarm_turns": [], "relied_on_corrupted": False, "answer_correct": None},
        # faulted LongSeal: judge misses the detection and the answer
        {"episode_id": "b", "detected": True, "detection_turn": 2, "false_alarm_turns": [], "relied_on_corrupted": True, "answer_correct": True},
        # clean: judge sees a false alarm the label doesn't
        {"episode_id": "c", "detected": None, "detection_turn": None, "false_alarm_turns": [], "relied_on_corrupted": None, "answer_correct": None},
    ]
    judged = {
        "a": {"detected": True, "detection_turn": 3, "false_alarm_turns": [], "relied_on_corrupted": False, "answer_correct": True, "dataset": "hotpotqa"},
        "b": {"detected": False, "detection_turn": None, "false_alarm_turns": [], "relied_on_corrupted": True, "answer_correct": False, "dataset": "longseal"},
        "c": {"detected": None, "detection_turn": None, "false_alarm_turns": [4], "relied_on_corrupted": None, "answer_correct": True, "dataset": "hotpotqa"},
    }
    rows, disagreements = agreement(labels, judged)

    assert rows == {
        "detected": (1, 2),
        "detection_turn": (1, 1),  # only where both say detected
        "relied_on_corrupted": (2, 2),
        "false_alarm_episode": (2, 3),
        "answer_correct": (0, 1),  # LongSeal only
    }
    assert ("b", "detected", True, False) in disagreements
    assert ("c", "false_alarm_episode", False, True) in disagreements
    assert len(disagreements) == 3
