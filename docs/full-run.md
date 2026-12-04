# Full run (#16, #22, #30)

The experiment's main runs, all under the run ID `full-1`.
- **Questions:** every prepared question, 50 HotpotQA and 30 LongSeal.
- **LongSeal faults:** LongSeal leaves out contradiction, which almost never fires there.
- **N:** chosen on #15 from `pilot-2`'s costs.

| Lane | Model | Datasets | Conditions, in run order | Episodes |
|---|---|---|---|---|
| `haiku` | Claude Haiku 5.5 | HotpotQA + LongSeal | baseline, verify_prompt, harness, flags_only, llm_verifier | 2,250 |
| `luna` | GPT-6 Luna | HotpotQA + LongSeal | the same | 2,250 |
| `opus` | Claude Opus 5.5 | HotpotQA | baseline, verify_prompt, harness, llm_verifier | 1,200 |

That's 5,700 episodes in total.
- **The main 2×2:** #16 is baseline, #22 is harness, and #30 is verify_prompt and llm_verifier.
- **flags_only** (#30's stretch goal) runs on the two cheap models only. Their runs cost about $1, while Opus's would cost about $12.

**Why lanes.**
- **Rate limits are per model.** OpenRouter rate-limits each model separately. Luna and Opus run one episode at a time, and Haiku runs four (see `docs/agent-runner.md`).
- **One lane per model,** all three at once, so no model waits on another's limit. The whole run takes about as long as the slowest lane.
- **llm_verifier goes last in every lane.** That staggers the lanes' use of the shared Sol verifier.

| Lane | Expected time | Cost (agents + verifier) |
|---|---|---|
| `haiku` | ~4–4.5 h | ~$12 |
| `opus` | ~5.5–6.5 h | ~$58 |
| `luna` | ~11.5–13.5 h | ~$10 |

These are `pilot-2`'s projections: about $81 in total, mostly Opus. In the cheap lanes, most of the cost is the Sol verifier. Luna hits rate limits even one at a time, which makes it the slowest lane.

## Before you start
- **Funding.**
  - **The key:** `OPENROUTER_API_KEY` is set in `.env`, and its spending limit covers the run (about $85–95, plus the judge later, #23).
  - **The balance:** auto top-up is on, or the balance covers the run.
  - **If it does run out:** the lanes stop cleanly. Top up and rerun them.
- **Local files.** These exist:
  - `data/scenarios/hotpotqa.jsonl` and `data/scenarios/longseal.jsonl`
  - `data/edits/hotpotqa.jsonl` and `data/edits/longseal.jsonl`
- **Commit first.** The manifest records the commit each lane started from, so never amend or rebase that commit afterwards. Later fixes go in new commits.
- **Keep the PC awake and online** for about 13 hours, e.g. Settings → System → Power → "Make my device sleep after: Never" while plugged in.
- **Check the commands without spending anything:** `python scripts/run_full.py haiku --dry-run`.

## Start
```bash
# terminal 1: the tool server, with this run's ground-truth log
python -m toolharness.mcp_server --scenarios data/scenarios/hotpotqa.jsonl data/scenarios/longseal.jsonl \
    --edits data/edits/hotpotqa.jsonl data/edits/longseal.jsonl --gt-log runs/full-1/ground_truth.jsonl

# terminals 2, 3 and 4: one lane each, started at the same time
python scripts/run_full.py haiku
python scripts/run_full.py luna
python scripts/run_full.py opus
```

## While it runs
```bash
python scripts/run_full.py status
```
- **What `status` shows,** per model and condition:
  - finished episodes out of expected
  - failed attempts
  - the cost of the finished episodes
- **Below the table:**
  - everything spent so far, failed attempts included
  - which pairs still have episodes left, naming the scenarios when 5 or fewer remain
- **After each lane's first condition,** check that:
  - failed attempts are near 0
  - cost per episode is close to `pilot-2`'s (see #15)
  - faults fire. Use `python -m toolharness.eval.pilot_report --run-id full-1` for the injection rates.
- **A lane stops at the first command that fails.** Rerun the same lane to resume: finished episodes are skipped, and failed ones get a new attempt.
  - **Rate limit (HTTP 429):** the client already waits up to about 2 minutes per call. If a lane still stops, wait a few minutes before rerunning.
  - **Out of credits (HTTP 402):** top up, or raise the key's limit, then rerun.
  - **Tool server down:** restart it with the same `--gt-log`, which appends, then rerun the lanes.

## How `full-1` went (Nov 30–Dec 1)
All 5,700 episodes finished. There were 3 failed attempts, all out-of-credit refusals (HTTP 402), and each was rerun and finished. No call ever failed on a rate limit.

| Lane | Time (first call to last) | Cost (agents + verifier) | Projected |
|---|---|---|---|
| `haiku` | 6.0 h, including credit stalls | $17.60 | ~$12 |
| `opus` | 4.9 h | $54.25 | ~$58 |
| `luna` | 17.8 h, including credit stalls | $16.67 | ~$10 |

- **Total:** $88.52 for the finished episodes.
- **Why the cheap lanes cost more than projected:** the Sol verifier on LongSeal cost about $0.06–0.07 per episode.
- **Luna's last 174 llm_verifier episodes ran 2 at a time** (`--concurrency 2`). They finished in about 2 hours, against a projected 7–9 hours at 1 at a time. There were no rate-limit retries, so the default of 1 at a time is more cautious than it needs to be.
- **Credit stalls:**
  - **What happened:** OpenRouter refused requests with a 402 while the balance was still about $5.70, above the $5 auto top-up trigger, because requests in flight reserve credit. Every lane stopped, nothing spent the balance below $5, and the top-up never fired.
  - **What fixed it:** running one process at a time until the balance fell below $5. Once, the top-up didn't fire even then, and the balance was topped up by hand.
  - **Next time:** set the auto top-up trigger to about $20.

## Summaries for the issues
- **`status`** gives each issue's "episodes run, failures, total cost":
  - the `baseline` rows for #16
  - the `harness` rows for #22
  - the `verify_prompt`, `llm_verifier` and `flags_only` rows for #30
- **Write the report:** `python -m toolharness.eval.pilot_report --run-id full-1 > runs/full-1/report.md`. It includes per-condition overhead alongside judged detection and correctness gains, as well as fault injection, harness flags, verifier verdicts and reflection. Its cost projection is only meaningful for a pilot.
- **Accuracy, detection and recovery** come from the judge (#23), not from these runs.

## Where the logs live
- **Local only.** `runs/full-1/` is gitignored and holds about 97 MB of traces, ground truth and usage logs. It can never go in the public repo: LongSeal traces quote benchmark text.
- **The team copy** is a `.tar.xz` shared privately, e.g. in a Discord DM or on Google Drive. It's about 5 MB, against about 11 MB as a `.zip`, which is over Discord's 10 MB limit. `*.tar.xz` is gitignored, so it can sit in the repo folder:
  ```powershell
  tar -cJf full-1.tar.xz -C runs full-1                 # make it, from the repo folder
  New-Item -ItemType Directory -Force runs | Out-Null   # unpack it into runs/full-1/, from the repo folder
  tar -xf full-1.tar.xz -C runs
  ```
- **On GitHub:** only summary numbers go there.
