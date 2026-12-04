# Proxy and agent attribution analysis

Regenerate the offline attribution table after a run has been judged:

```sh
.venv/bin/python scripts/analyze_attribution.py --run-id full-1
```

The command reads `runs/<run-id>/traces`, `ground_truth.jsonl`, and `judge/verdicts.jsonl`; it makes no model calls. It writes tidy rows to `results/attribution.csv`. `numerator`, `denominator`, and `value` are supplied for rates, so the CSV can be grouped directly for tables and figures.

Rows are split by model, dataset, and scheduled fault type. Proxy metrics are response-level and use only calls that reached the server. Precision is corrupted responses flagged / all flagged responses. Recall is corrupted responses flagged / all corrupted responses. False-flag rates are reported for clean responses before/no corruption, clean responses after corruption, tool errors, and all noncorrupted responses. The post-corruption clean-response rate is separate because such a response can genuinely conflict with the corrupted one; the combined rate is included for a strict injector-ground-truth view.

Agent detection conditional on flags is episode-level among injected faults: judge-detected episodes / episodes whose corrupted response was flagged, and the same rate among episodes where it was not flagged. “Correct flag ignored” is undetected episodes / injected episodes whose corrupted response was flagged. “Agent false alarm given proxy clean flag” uses judge false-alarm turns / turns containing at least one flagged, noncorrupted, non-error response. Flagged tool errors are excluded because they are not clean responses; tool-error flag rates are reported separately. The judge stores false alarms by turn rather than by tool call, so a false alarm in the same turn as multiple tool responses cannot be attributed to a specific response with certainty.

Condition outcome rows report judge answer correctness, detection, reliance, recovery, and false-alarm episode rates. Marginal rows give `harness - verify_prompt` (flags added to the same verification prompt) and, where both were run, `flags_only - baseline` (the no-prompt stretch comparison). Detection, reliance, and recovery use only actually injected episodes; clean-episode false alarms use only episodes without injection. General false-alarm episode rates use all episodes, including `none`, as the experiment specification requires.

The report figure `results/figures/proxy_agent_attribution` is a concise four-panel summary by dataset × fault type. It pools numerators and denominators across models for proxy precision/recall/clean false-flag rate, conditional agent detection, both over-reliance rates, and marginal detection, answer-accuracy, and false-alarm changes. The last panel compares both `harness - verify_prompt` and the `flags_only - baseline` stretch. Model-level metrics, the extra post-corruption/tool-error false-flag rates, and all six marginal outcome differences remain available in `results/attribution.csv`; the figure labels say where pooling occurs. “—” denotes an unavailable group comparison.
