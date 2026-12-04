#!/usr/bin/env python3
"""Create report-ready figures from metrics and companion analysis CSVs.

Usage: python scripts/plot_metrics.py
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


CONDITION_ORDER = ("baseline", "verify_prompt", "llm_verifier", "harness", "flags_only")
OUTCOMES = (
    ("outcome_detected_recovered_rate", "Detected + recovered"),
    ("outcome_detected_not_recovered_rate", "Detected, not recovered"),
    ("outcome_undetected_correct_rate", "Undetected, correct"),
    ("outcome_undetected_wrong_rate", "Undetected, wrong"),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required analysis data is missing: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row: dict[str, str], key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def weighted(rows: list[dict[str, str]], value_key: str = "value", weight_key: str = "metric_n") -> float | None:
    pairs = [(number(r, value_key), number(r, weight_key)) for r in rows]
    pairs = [(v, w) for v, w in pairs if v is not None and w is not None and w > 0]
    return sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else None


def save(fig: plt.Figure, outdir: Path, name: str) -> None:
    fig.savefig(outdir / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def legend_section(label: str) -> Line2D:
    return Line2D([], [], linestyle="", marker="", label=label)


def plot_heatmaps(rows: list[dict[str, str]], outdir: Path) -> int:
    selected = [r for r in rows if r["metric"] == "detection_rate" and r["fault_type"] != "none"]
    models = sorted({r["model"] for r in selected if r["model"] != "all"})
    faults = sorted({r["fault_type"] for r in selected})
    count = 0
    for condition in CONDITION_ORDER:
        group = [r for r in selected if r["condition"] == condition]
        if not group:
            continue
        matrix = np.full((len(models), len(faults)), np.nan)
        for i, model in enumerate(models):
            for j, fault in enumerate(faults):
                value = weighted([r for r in group if r["model"] == model and r["fault_type"] == fault])
                if value is not None:
                    matrix[i, j] = value
        fig, ax = plt.subplots(figsize=(max(7, len(faults) * 1.15), max(3.2, len(models) * .8)))
        cmap = plt.get_cmap("YlGnBu").copy()
        cmap.set_bad("#eeeeee")
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(faults)), [f.replace("_", " ") for f in faults], rotation=30, ha="right")
        ax.set_yticks(range(len(models)), models)
        ax.set_xlabel("Fault type")
        ax.set_ylabel("Model")
        ax.set_title(f"Detection rate by model and fault · {condition.replace('_', ' ')}")
        for i in range(len(models)):
            for j in range(len(faults)):
                text = "—" if np.isnan(matrix[i, j]) else f"{matrix[i,j]:.0%}"
                ax.text(j, i, text, ha="center", va="center", color="#17202a" if np.isnan(matrix[i,j]) or matrix[i,j] < .65 else "white", fontsize=9)
        fig.colorbar(image, ax=ax, label="Detection rate", format="%.0%%")
        fig.tight_layout()
        save(fig, outdir, f"detection_heatmap_{condition}")
        count += 1
    return count


def plot_turns(rows: list[dict[str, str]], outdir: Path) -> bool:
    selected = [r for r in rows if r["metric"] == "mean_turns_to_detection" and r["fault_type"] != "none" and r["condition"] in ("baseline", "harness")]
    faults = sorted({r["fault_type"] for r in selected})
    if not faults:
        return False
    values = {c: [weighted([r for r in selected if r["condition"] == c and r["fault_type"] == f]) for f in faults] for c in ("baseline", "harness")}
    x = np.arange(len(faults)); width = .36
    fig, ax = plt.subplots(figsize=(max(7, len(faults) * 1.2), 4.4))
    for offset, condition, color in ((-width/2, "baseline", "#7b8da6"), (width/2, "harness", "#2878b5")):
        vals = [v if v is not None else 0 for v in values[condition]]
        bars = ax.bar(x + offset, vals, width, label=condition.replace("_", " ").title(), color=color)
        for bar, val in zip(bars, values[condition]):
            if val is None:
                ax.text(bar.get_x()+bar.get_width()/2, .03, "n/a", ha="center", va="bottom", rotation=90, fontsize=8, color="#555")
    ax.set_xticks(x, [f.replace("_", " ") for f in faults], rotation=25, ha="right")
    ax.set_ylabel("Mean turns to detection")
    ax.set_title("Turns to detection among detected fault episodes")
    ax.legend(frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, outdir, "turns_to_detection_baseline_vs_harness")
    return True


def plot_false_alarms(rows: list[dict[str, str]], outdir: Path) -> bool:
    selected = [r for r in rows if r["metric"] == "false_alarm_rate" and r["fault_type"] != "all" and r["condition"] in CONDITION_ORDER]
    conditions = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in selected)]
    if not selected:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.6))
    plotted = []
    for condition in conditions:
        val = weighted([r for r in selected if r["condition"] == condition])
        if val is not None:
            plotted.append((condition, val))
    bars = ax.bar([c.replace("_", " ").title() for c, _ in plotted], [v for _, v in plotted],
                  color=["#c65d4b" if c == "harness" else "#75879b" for c, _ in plotted])
    for bar, (_, val) in zip(bars, plotted):
        ax.annotate(f"{val:.1%}", (bar.get_x() + bar.get_width() / 2, val),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("False-alarm episode rate")
    plotted_max = max((v for _, v in plotted), default=0)
    ax.set_ylim(0, max(.05, min(1, plotted_max * 1.10)))
    ax.set_title("False-alarm rate by condition")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, outdir, "false_alarm_rate_comparison")
    return True


def plot_outcomes(rows: list[dict[str, str]], outdir: Path) -> bool:
    selected = [r for r in rows if r["metric"].startswith("outcome_") and r["fault_type"] != "none" and r["condition"] in CONDITION_ORDER]
    conditions = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in selected)]
    if not conditions:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(conditions)); bottom = np.zeros(len(conditions))
    colors = ("#318c63", "#e2a33a", "#4387b7", "#bd5c55")
    for (metric, label), color in zip(OUTCOMES, colors):
        vals = [weighted([r for r in selected if r["condition"] == c and r["metric"] == metric]) or 0 for c in conditions]
        ax.bar(x, vals, bottom=bottom, label=label, color=color)
        bottom += np.array(vals)
    ax.set_xticks(x, [c.replace("_", " ").title() for c in conditions])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of injected-fault episodes")
    ax.set_title("Outcome breakdown by condition")
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, outdir, "outcome_breakdown_by_condition")
    return True


def plot_pareto(rows: list[dict[str, str]], outdir: Path) -> bool:
    selected = [r for r in rows if r["condition"] != "baseline" and number(r, "detection_gain_vs_baseline") is not None and number(r, "incremental_cost_usd_per_episode_vs_baseline") is not None]
    if not selected:
        return False
    conditions = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in selected)]
    datasets = sorted({r["dataset"] for r in selected})
    models = sorted({r["model"] for r in selected})
    colors = dict(zip(conditions, plt.get_cmap("Dark2").colors))
    markers = {"hotpotqa": "o", "longseal": "s"}
    model_edges = dict(zip(models, plt.get_cmap("tab10").colors))
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    for row in selected:
        ax.scatter(float(row["incremental_cost_usd_per_episode_vs_baseline"]),
                   float(row["detection_gain_vs_baseline"]),
                   s=66, alpha=.8, color=colors[row["condition"]],
                   marker=markers.get(row["dataset"], "o"),
                   edgecolor=model_edges[row["model"]], linewidth=1.25)
    ax.axhline(0, color="#777", linewidth=.8)
    ax.axvline(0, color="#777", linewidth=.8)
    ax.set_ylabel("Detection-rate gain vs baseline")
    ax.set_xlabel("Incremental total cost vs baseline (USD / episode)")
    ax.set_title("Detection gain versus cost overhead")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.15)
    condition_handles = [Line2D([], [], marker="o", linestyle="", color=colors[c], label=c.replace("_", " ").title()) for c in conditions]
    dataset_handles = [Line2D([], [], marker=markers.get(d, "o"), linestyle="", color="#555", label=d.title()) for d in datasets]
    model_handles = [Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=model_edges[m], markeredgewidth=1.5, label=m) for m in models]
    ax.legend(handles=[legend_section("Condition")] + condition_handles + [legend_section("Dataset")] + dataset_handles + [legend_section("Model")] + model_handles,
              ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14),
              columnspacing=1.2, handletextpad=.45)
    fig.tight_layout(rect=(0, .08, 1, 1))
    save(fig, outdir, "detection_gain_vs_cost_overhead")
    return True


def plot_attribution(rows: list[dict[str, str]], outdir: Path) -> bool:
    if not rows:
        return False
    groups = sorted({(r["dataset"], r["fault_type"]) for r in rows}, key=lambda x: (x[0], x[1]))
    if not groups:
        return False
    dataset_names = {"hotpotqa": "HotpotQA", "longseal": "LongSeal"}
    labels = [f"{dataset_names.get(d, d)}\n{f.replace('_', ' ')}" for d, f in groups]

    def pooled(group_rows: list[dict[str, str]]) -> float | None:
        numerator = sum(number(r, "numerator") or 0 for r in group_rows)
        denominator = sum(number(r, "denominator") or 0 for r in group_rows)
        return numerator / denominator if denominator else None

    def metric_values(analysis: str, metric: str, comparison: str = "") -> list[float | None]:
        return [pooled([r for r in rows if r["analysis"] == analysis and r["metric"] == metric
                        and r["comparison"] == comparison and (r["dataset"], r["fault_type"]) == g])
                for g in groups]

    fig, axes = plt.subplots(4, 1, figsize=(15, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1, 1, 1.15]})
    x = np.arange(len(groups))
    palette = {"precision": "#3b78a5", "recall": "#3d9872", "false_flag_rate_clean": "#c65d4b"}
    for metric, label in (("precision", "Precision"), ("recall", "Recall"), ("false_flag_rate_clean", "False-flag rate")):
        vals = metric_values("proxy_detector", metric)
        axes[0].scatter(x, [v if v is not None else np.nan for v in vals], label=label,
                        color=palette[metric], s=34, marker={"precision":"o", "recall":"s", "false_flag_rate_clean":"^"}[metric])
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("Proxy alone")
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))

    yes = metric_values("agent_given_proxy", "agent_detection_probability", "flagged")
    no = metric_values("agent_given_proxy", "agent_detection_probability", "not_flagged")
    for i, (a, b) in enumerate(zip(yes, no)):
        if a is not None and b is not None:
            axes[1].plot([i, i], [b, a], color="#cbd2d9", linewidth=1, zorder=1)
    axes[1].scatter(x, [v if v is not None else np.nan for v in yes], label="Fault flagged", color="#2878b5", s=34)
    axes[1].scatter(x, [v if v is not None else np.nan for v in no], label="Fault not flagged", color="#d58b32", s=34, marker="s")
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("Agent detects")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))

    false_given_clean = metric_values("over_reliance", "agent_false_alarm_turn_given_proxy_clean_flag_turn")
    ignored = metric_values("over_reliance", "agent_ignores_correct_fault_flag")
    axes[2].scatter(x - .08, [v if v is not None else np.nan for v in false_given_clean],
                    label="False alarm | clean flag", color="#c65d4b", s=34)
    axes[2].scatter(x + .08, [v if v is not None else np.nan for v in ignored],
                    label="Ignores correct flag", color="#8064a2", s=34, marker="s")
    axes[2].set_ylim(0, 1); axes[2].set_ylabel("Over-reliance")
    axes[2].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))

    # Pool counts from condition_outcomes first, then take condition deltas;
    # this avoids averaging model-level differences with unequal denominators.
    outcome_metrics = (("detection_rate", "Detection gain", "#2878b5"),
                       ("answer_correctness", "Answer accuracy gain", "#3d9872"),
                       ("false_alarm_episode_rate", "False-alarm change", "#c65d4b"))
    for metric_i, (metric, label, color) in enumerate(outcome_metrics):
        for offset, high, low, comp, marker in (
            (-.035, "harness", "verify_prompt", "harness_minus_verify_prompt", "o"),
            (.035, "flags_only", "baseline", "flags_only_minus_baseline", "s"),
        ):
            deltas = []
            for dataset, fault in groups:
                rates = {}
                for condition in (high, low):
                    condition_rows = [r for r in rows if r["analysis"] == "condition_outcomes" and
                                      r["condition"] == condition and r["metric"] == metric and
                                      (r["dataset"], r["fault_type"]) == (dataset, fault)]
                    rates[condition] = pooled(condition_rows)
                deltas.append(rates[high] - rates[low] if rates[high] is not None and rates[low] is not None else None)
            axes[3].plot(x + (metric_i - 1) * .16 + offset, [v if v is not None else np.nan for v in deltas],
                         marker=marker, linestyle="", color=color,
                         label=f"{label} · {high.replace('_', ' ')}")
    axes[3].axhline(0, color="#777", linewidth=.8)
    axes[3].set_ylabel("Marginal change")
    axes[3].legend(frameon=False, ncol=1, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))

    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(x, labels, rotation=35, ha="right", fontsize=8)
    axes[-1].set_xlabel("Dataset × fault type (rates pooled across models)")
    fig.suptitle("Proxy versus agent attribution", fontsize=14, y=.995)
    fig.text(.5, .005, "Marginal change = high condition − comparator; positive false-alarm change is worse. Full model-level rates and denominators are in attribution.csv.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .025, .78, .97), h_pad=.8)
    save(fig, outdir, "proxy_agent_attribution")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--overhead", type=Path, default=Path("results/overhead.csv"))
    parser.add_argument("--attribution", type=Path, default=Path("results/attribution.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    metrics = read_csv(args.metrics)
    overhead = read_csv(args.overhead)
    attribution = read_csv(args.attribution)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    made = plot_heatmaps(metrics, args.output_dir)
    made += plot_turns(metrics, args.output_dir)
    made += plot_false_alarms(metrics, args.output_dir)
    made += plot_outcomes(metrics, args.output_dir)
    made += plot_pareto(overhead, args.output_dir)
    made += plot_attribution(attribution, args.output_dir)
    if not made:
        raise ValueError("No figures could be generated; check that the input CSVs contain supported metric rows")
    print(f"Wrote {made} figures ({made * 2} PNG/PDF files) to {args.output_dir}")


if __name__ == "__main__":
    main()
