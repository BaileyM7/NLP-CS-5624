# toolharness

A shared Python project for building and evaluating tool‑using agents.

## Setup

```bash
# Clone the repository
git clone https://github.com/BaileyM7/NLP-CS-5624.git
cd NLP-CS-5624

# Create a virtual environment (Technically optional)
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate

# Install the package in editable mode with development extras
pip install -e .[dev]
```

## Configuration

Copy the example environment file and fill in your OpenRouter API key:

```bash
cp .env.example .env
# edit .env and set OPENROUTER_API_KEY=your_key_here
```

## Running tests

```bash
pytest
```

The placeholder test should pass, confirming the package installs correctly.

## Experiment documentation

- [Experiment specification](docs/experiment-spec.md): conditions, fault definitions, outcome metrics, and episode budgets.
- [Trace format](docs/trace-format.md): episode and turn schema, JSONL helpers, and ground-truth separation.
- [Fault injector](docs/fault-injector.md): injection behavior and fault implementation notes.
- [Tool server](docs/tool-server.md): local MCP server setup and tool interface.
- [LLM client](docs/llm-client.md): model registry, OpenRouter client, cost tracking and the model smoke test.
- [Agent runner](docs/agent-runner.md): running episodes and batches, budget rules, the thought argument, run files.
- [Harness](docs/harness.md): the harness layer, the `_harness` line and its checks.
- [Pilot](docs/pilot.md): running the pilot stages, the report and cost projection, and hand labeling.
- [Run overview](docs/run-overview.md): brief summary of the completed `full-1` results.
- [Attribution analysis](docs/attribution-analysis.md): proxy versus agent contribution metrics and CSV definitions.
- [Overhead analysis](docs/overhead-analysis.md): per-condition tokens, cost, latency, and detection gains.

## Figures

Regenerate all report figures from the latest metrics and companion analyses with:

```bash
.venv/bin/python scripts/plot_metrics.py
```

The command reads `results/metrics.csv`, `results/overhead.csv`, and `results/attribution.csv`, then writes 300 dpi PNG and vector PDF versions under `results/figures/`. Regenerate the overhead and attribution CSVs from a completed run first when those inputs are out of date.

## Project layout

```
src/toolharness/
    data/      # dataset loading + Scenario model (HotpotQA, LongSeal)
    app/       # mock application: the "real" tools with ground truth
    mcp_server/ # MCP server exposing the tools
    injector/  # fault injector: corrupts scheduled tool responses
    llm/       # model registry + OpenRouter client (tool calls, retries, cost)
    harness/   # harness layer: checks each tool response and adds the _harness line
    agent/     # ReAct agent runner: episode loop, budget limits, batch runs
    eval/      # evaluation utilities
tests/        # test suite
scripts/      # helper scripts
docs/         # documentation
```

Feel free to extend the package with actual functionality.
