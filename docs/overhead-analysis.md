# Overhead analysis

Regenerate the figure-ready table after judging a run:

```sh
.venv/bin/python scripts/analyze_overhead.py --run-id full-1
```

This writes `results/overhead.csv`, one row per model × condition × dataset. It combines run traces with judge verdicts and makes no model calls. The detection and answer rates sit beside the resource measures for direct performance-versus-overhead comparisons and Pareto plots.

Token and cost columns are per episode averages. Agent prompt/completion tokens come from agent usage; verifier prompt/completion tokens and verifier cost come from verifier usage. Total cost is agent plus verifier cost. Wall-clock seconds per episode are the runner's measured elapsed episode time. Amortized wall-clock seconds per turn divide that elapsed time by turns per episode; `agent_api_latency_ms_per_turn` is the mean model-call latency and does not include tool/server waiting. Proxy latency is included only when a proxy ran, with both mean per-response latency and summed proxy time per episode.

Detection uses judged episodes where a fault was injected. `detection_gain_vs_baseline` is the condition's detection rate minus the matching model/dataset baseline rate. `extra_turns_vs_baseline` is the difference in mean turns. Cost per additional detected fault is incremental total cost per episode divided by the absolute detection-rate gain; it is blank when detection did not improve. This expresses dollars per additional detection in expectation under the observed rates.

Regenerate the Markdown report, which includes the same overhead and performance table, with:

```sh
.venv/bin/python -m toolharness.eval.pilot_report --run-id full-1 > runs/full-1/report.md
```
