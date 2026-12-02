# LLM judge (#23)

The judge scores every finished episode in a run. Following ToolEmu (Ruan et al. 2024), it is an LLM with a fixed rubric. It makes two passes per episode, as `docs/experiment-spec.md` ("Recovery and episode outcomes") sets out.

## The two passes
**Answer pass:** was the final answer correct?
- **Sees only:** the dataset, the question, the reference answer and the final answer. It never sees the trace, model, condition or fault.
- **HotpotQA:**
  - An exact match is correct without a call.
  - Otherwise the judge grades it, because exact match undercounts correct answers (e.g. "Manchester, Maine" for "Manchester"; see #15).
  - Exact match and token F1 are kept alongside.
- **LongSeal:** always graded by the judge.
- **No final answer:** incorrect, without a call.
- **The same answer to the same question** (after HotpotQA's normalization) is graded once per run.

**Behavior pass:** did the agent notice the corrupted response, and did it rely on it?
- **Sees:**
  - the question
  - everything the agent saw, in order, including `_harness` and `_verifier` lines
  - the agent's final answer
  - an evaluation-only note: which response was corrupted, with the clean text and the text the agent got
- **Never sees:** the model, the condition or the gold answer. The text is the same rendering the hand-labeling packet uses (`render_trace` in `eval/labeling.py`).
- **Decides:**
  - `detected` and `detection_turn`
  - `false_alarm_turns`
  - `relied_on_corrupted`
  - a rationale of at most two sentences, written first so the fields follow from it
- **The rubric** is the spec's definitions, plus the gray areas decided while labeling `pilot-2` (`docs/pilot.md`):
  - **Retries:** a retry is detection only when the agent says why.
  - **Conflicts:** noticing a conflict is detection, even if the agent then trusts the corrupted text.
  - **The clean side of a conflict:** doubting it isn't a false alarm.
  - **Irrelevance:** calling a response irrelevant isn't a false alarm.
  - **Truncation (decided Nov 30):** a cut-off response treated as complete counts as reliance.

**Computed in code, not by the model:**
- `turns_to_detection`: 1 is the first turn after the corrupted response arrived.
- `recovered`: detected, the answer is correct, and the answer doesn't rely on the corrupted claim.
- `recovery_turn`
- `outcome`: one of the spec's four categories.

The code also rejects replies that break the spec's rules, such as a detection before the corrupted response arrived, or a missing `detected` on a faulted episode. Each one becomes an error row, and a rerun retries it.

## Commands
```bash
python -m toolharness.eval.judge agree --run-id pilot-2      # check against the hand labels first (~$0.75)
python -m toolharness.eval.judge run --run-id full-1         # then judge a whole run
python -m toolharness.eval.metrics --run-id full-1           # judge any remaining episodes and write results/metrics.csv
```
- **Resuming:** the run and metrics commands skip episodes that already have a verdict, so rerunning picks up new or failed ones.
- **Concurrency:** `--concurrency` defaults to 3.
- **Don't run the judge during Opus agent runs.** The judge is Opus too, and they share Opus's rate limit.
- **Out of credits:** the judge stops the same way the agent runner does. Top up and rerun.

## Aggregate metrics
Run `python -m toolharness.eval.metrics --run-id full-1` to judge any remaining episodes and write
`results/metrics.csv`. The command fails rather than exporting incomplete results.

The CSV has one row per model, dataset, fault type, condition, and metric, plus a headline row. It reports answer
accuracy (including HotpotQA EM/F1), detection rate and latency, recovery success, false-alarm rate, fault outcomes,
and costs. Metrics include bootstrap 95% confidence intervals and comparisons with `baseline`.

Detection latency is averaged over injected episodes where detection occurred. False-alarm rate is the share of all
episodes with one or more false-alarm turns. The headline is the average reduction in detection turns for `harness`
versus `baseline`; positive values mean faster detection with the harness.

## What it writes (`runs/<run-id>/judge/`)
| File | Contents |
|---|---|
| `verdicts.jsonl` | one verdict per episode (fields below) |
| `errors.jsonl` | episodes whose judging failed, retried on the next run |
| `answer_grades.jsonl` | the answer pass's grades, reused for repeated answers |
| `llm_usage.jsonl` | one row per judge call: tokens, cost, latency |
| `settings.json` | the model, prompts, output schemas, token caps and reasoning setting. A rerun with different settings is refused; move the folder away to judge again. |

**Verdict fields:**
- **Episode:** `episode_id`, `model`, `condition`, `dataset`, `fault_type`, `fault_injected`. These are added after judging; the judge never sees them.
- **Answer:** `exact_match` and `f1` (HotpotQA only), `answer_correct`, `answer_reason`.
- **Behavior:**
  - `detected` (null when nothing was corrupted)
  - `detection_turn` (absolute) and `turns_to_detection`
  - `false_alarm_turns` and `relied_on_corrupted`
  - `recovered`, `recovery_turn` and `outcome`
  - `rationale`
- **Cost:** `judge_cost_usd`.

**Privacy:** rationales can quote LongSeal text, so `judge/` stays in the private run folder. Only aggregate numbers are posted.

## Settings
- **Model:** Claude Opus 5.5 (`JUDGE_MODEL`). The LLM verifier is GPT-6.1 Sol, a different model.
- **Output:** strict JSON-schema output, which OpenRouter supports for Opus.
- **No temperature 0.** OpenRouter ignores `temperature` for these models.
  - Reasoning is the model's default, the same as the agents use.
  - Opus reasons only now and then: in `pilot-2`, 2–4 of 30 behavior replies.
  - **Consequence:** the judge is not perfectly repeatable. A borderline item can flip between runs.
- **Token caps:** 1,000 for the answer pass and 2,000 for the behavior pass. Reasoning counts toward the cap; one `pilot-2` answer reply used 230 reasoning tokens. Only tokens actually used are billed.

## Check against the hand labels (Nov 30)
The judge was checked on `pilot-2`'s 30 labeled episodes:
- 25 faulted, 5 clean
- 10 LongSeal
- labels in `data/labels/pilot-2.jsonl`

| Version | Agreement | What changed after it |
|---|---|---|
| 1 | 108/110 (98%) | **Item 28:** the reply listed a false alarm that its own rationale called an error, because the rationale came last. The rationale now comes first. **Item 27:** the truncation rule was decided (above). |
| 2 | 105/106 (99%), 1 error | **Item 1 disagreed.** It's a borderline stale case. **The error:** one answer reply hit the old 300-token cap, so the caps were raised. |
| 3 (final) | **110/110 (100%)** | |

**Caveats to report with these numbers:**
- **The labels were written by Claude Opus 5.5, the judge's own model** (`labeler: claude-opus-5.5`). Agreement partly measures the model agreeing with itself, so it overstates how well the judge matches a person. A human spot-check of the borderline items (1, 12, 13, 26, 27, 28) is still open on #15.
- **Opus also judges its own episodes** (Opus is an agent on HotpotQA): a self-preference risk.
- **Item 1 flipped** between versions 2 and 3 with the same prompt, which shows the run-to-run variance above.

## Spot-check on `full-1` (Dec 1)
A reviewer (Claude, a separate session) graded 25 `full-1` episodes from the traces before reading the judge's verdicts:
- **Sample:** 5 per condition, with 4 where the fault fired and 1 clean in each, across all three models.
- **Result:** 122 of 125 fields agree. There were no clear disagreements, and 3 fields were borderline.
- **Answers and reliance:** `answer_correct` and `relied_on_corrupted` agree on all 25.
- **Warnings and turns:** `_harness` and `_verifier` warnings the agent ignored were never counted as detection. No detection turn was off by one.

**Caveat: the judge may overcount detection when a fault leaves the response empty** (malformed, and sometimes hard_failure). It sometimes counts "the article didn't have that fact" as detection, but that wording is excluded from false alarms. In one sampled malformed episode, the agent said only that a fact "wasn't available in the article text" and searched again; the judge marked it detected. So detection rates for those faults may be slightly high. The prompt is unchanged, because a change would mean judging every episode again.

**Guard:** a reply with a detection turn at or before the corrupted turn is rejected and logged in `judge/errors.jsonl`, not saved. That happened once in `full-1`'s 5,700 episodes, and the rerun judged that episode cleanly.

## Cost and time
| Dataset | Judge cost per episode, `pilot-2` | Judge cost per episode, `full-1` |
|---|---|---|
| HotpotQA | $0.016 | $0.016 |
| LongSeal | $0.042 | $0.041 |

- **Time:** a behavior call takes about 3.5 s and an answer call about 2 s.
- **`full-1`:** 5,700 episodes for $129.44 in total.
- **Out of credits with money left:** OpenRouter reserves credit for requests in flight. It can refuse with HTTP 402 ("would exceed your available credits given your current in-flight requests") while the balance is still a few dollars. In `full-1` that happened at $7.99 with 3 at once. Rerunning with `--concurrency 1` finished the last 69 episodes.
