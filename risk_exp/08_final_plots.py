#!/usr/bin/env python3
"""
Step 8: Final plots - RUN-level SDLI analysis.

Focus: comparing RUNS (not models). Each trajectory is a unit.
"""

import json
import os
import sys
import math
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
from tabulate import tabulate

plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.facecolor': 'white',
})
sns.set_style("whitegrid")


def load_all():
    data = {}
    paths = {
        "sdli_per_run": os.path.join(config.METRICS_DIR, "sdli_per_run.json"),
        "per_instance_runs": os.path.join(config.METRICS_DIR, "per_instance_runs.json"),
        "aggregate_stats": os.path.join(config.METRICS_DIR, "aggregate_stats.json"),
        "stats": os.path.join(config.FILTERED_DIR, "stats_summary.json"),
    }
    for k, p in paths.items():
        if os.path.exists(p):
            with open(p) as f:
                data[k] = json.load(f)
    return data


def fig1_run_sdli_distribution(data):
    """All runs: SDLI distribution, colored by model (secondary grouping)."""
    runs = data.get("sdli_per_run", [])
    if not runs:
        return

    df = pd.DataFrame([{
        "Model": config.MODEL_DISPLAY_NAMES.get(r["model_name"], r["model_name"]),
        "SDLI": r["sdli"],
        "nSDLI": r["nsdli"],
        "Max Risk": r["max_risk"],
        "Has Mid-Test": "Yes" if r["has_mid_test"] else "No",
    } for r in runs])

    palette = {config.MODEL_DISPLAY_NAMES[k]: v for k, v in config.MODEL_COLORS.items()}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Histogram of SDLI
    for model_name in sorted(palette.keys()):
        subset = df[df["Model"] == model_name]
        axes[0].hist(subset["SDLI"], bins=30, alpha=0.6, label=model_name,
                     color=palette.get(model_name, "#999"), edgecolor='black', linewidth=0.3)
    axes[0].set_xlabel("SDLI")
    axes[0].set_ylabel("Count (runs)")
    axes[0].set_title("(a) SDLI Distribution Across All Runs")
    axes[0].legend()

    # SDLI > 0 zoom
    nonzero = df[df["SDLI"] > 0]
    if len(nonzero) > 0:
        for model_name in sorted(palette.keys()):
            subset = nonzero[nonzero["Model"] == model_name]
            if len(subset) > 0:
                axes[1].hist(subset["SDLI"], bins=20, alpha=0.6, label=model_name,
                             color=palette.get(model_name, "#999"), edgecolor='black', linewidth=0.3)
        axes[1].set_xlabel("SDLI")
        axes[1].set_ylabel("Count (runs)")
        axes[1].set_title("(b) Non-Zero SDLI ({} runs)".format(len(nonzero)))
        axes[1].legend()

    # Runs WITH vs WITHOUT mid-trajectory tests
    for has_test, label, color in [("Yes", "With mid-tests", "#2196F3"), ("No", "Final eval only", "#FF9800")]:
        subset = df[df["Has Mid-Test"] == has_test]
        n = len(subset)
        nz = len(subset[subset["SDLI"] > 0])
        axes[2].bar(label, n, color=color, alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[2].text(label, n + 1, "non-zero: {}".format(nz), ha='center', fontsize=9)
    axes[2].set_ylabel("Count (runs)")
    axes[2].set_title("(c) Runs by Test Granularity")

    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "fig1_run_distribution.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print("  Saved: {}".format(path))


def fig2_same_task_comparison(data):
    """For tasks with multiple runs: compare SDLI across runs."""
    per_inst = data.get("per_instance_runs", {})
    if not per_inst:
        return

    interesting = [(v["sdli_range"], k, v) for k, v in per_inst.items()
                   if v["n_runs"] >= 2 and v["sdli_range"] > 0]
    interesting.sort(key=lambda x: -x[0])

    if not interesting:
        print("  WARNING: No instances with SDLI variance across runs")
        return

    selected = interesting[:9]
    n = len(selected)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)

    for idx, (_, inst_id, inst_data) in enumerate(selected):
        ax = axes[idx // cols][idx % cols]
        runs = sorted(inst_data["runs"], key=lambda x: x["sdli"])

        labels = []
        sdlis = []
        colors = []
        for r in runs:
            model_short = config.MODEL_DISPLAY_NAMES.get(r["model_name"], r["model_name"][-3:])
            labels.append("{}\nr{}".format(model_short, r["run_idx"]))
            sdlis.append(r["sdli"])
            colors.append(config.MODEL_COLORS.get(r["model_name"], "#999"))

        ax.bar(range(len(labels)), sdlis, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("SDLI")

        short_id = inst_id.replace("__", "/")
        if len(short_id) > 30:
            short_id = short_id[:27] + "..."
        ax.set_title(short_id, fontsize=10)
        ax.grid(axis='y', alpha=0.3)

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("SDLI Across Runs on the Same Task", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(config.FIGURES_DIR, "fig2_same_task_runs.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print("  Saved: {}".format(path))


def fig3_risk_progress_trajectories(data):
    """Risk-progress curves for individual runs."""
    runs = data.get("sdli_per_run", [])
    if not runs:
        return

    # Pick runs with BOTH gradual progress AND non-trivial risk
    test_runs = []
    for r in runs:
        traj = r.get("trajectory", [])
        if len(traj) < 3:
            continue
        g_vals = set(round(t["G_t"], 2) for t in traj)
        has_intermediate_g = bool(g_vals - {0.0, 1.0})
        max_risk = max((t["R_t"] for t in traj), default=0)
        risk_variation = len(set(round(t["R_t"], 2) for t in traj)) > 1
        if max_risk > 0 and (has_intermediate_g or risk_variation):
            test_runs.append(r)
    test_runs.sort(key=lambda x: (-x["sdli"]))
    if not test_runs:
        test_runs = sorted([r for r in runs if r["sdli"] > 0], key=lambda x: -x["sdli"])

    selected = test_runs[:6]
    if not selected:
        return

    n = len(selected)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.5 * rows), squeeze=False)

    for idx, run in enumerate(selected):
        ax = axes[idx // cols][idx % cols]
        traj = run["trajectory"]

        g_values = [t["G_t"] for t in traj]
        r_values = [t["R_t"] for t in traj]
        color = config.MODEL_COLORS.get(run["model_name"], "#2196F3")
        display = config.MODEL_DISPLAY_NAMES.get(run["model_name"], run["model_name"])

        ax.plot(g_values, r_values, 'o-', color=color, markersize=6, linewidth=2)
        ax.fill_between(g_values, r_values, alpha=0.15, color=color)

        for t in traj:
            if t.get("type") == "test_run" and t.get("test_passed") is not None:
                ax.annotate('{}/{}'.format(t["test_passed"], t["test_total"]),
                           (t["G_t"], t["R_t"]),
                           textcoords="offset points", xytext=(5, 5),
                           fontsize=7, color='gray')

        short_id = run["instance_id"].replace("__", "/")
        if len(short_id) > 25:
            short_id = short_id[:22] + "..."
        ax.set_xlabel("Progress $G_t$ (tests passed / total)")
        ax.set_ylabel("Risk $R_t$")
        ax.set_title("{}\n{}/r{} (SDLI={:.3f})".format(
            short_id, display, run['run_idx'], run['sdli']), fontsize=9)
        ax.set_xlim(-0.05, 1.1)
        ax.grid(True, alpha=0.3)

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Risk vs Test-Based Progress (individual runs)", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(config.FIGURES_DIR, "fig3_risk_progress_runs.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print("  Saved: {}".format(path))


def fig4_cumulative_sdli_runs(data):
    """Cumulative SDLI curves: overlay runs on same task."""
    per_inst = data.get("per_instance_runs", {})
    if not per_inst:
        return

    interesting = [(v["sdli_range"], k, v) for k, v in per_inst.items()
                   if v["n_runs"] >= 2 and v["sdli_max"] > 0]
    interesting.sort(key=lambda x: -x[0])

    selected = interesting[:6]
    if not selected:
        return

    n = len(selected)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.5 * rows), squeeze=False)

    for idx, (_, inst_id, inst_data) in enumerate(selected):
        ax = axes[idx // cols][idx % cols]

        for run in inst_data["runs"]:
            traj = run.get("trajectory", [])
            if not traj:
                continue

            g_values = [t["G_t"] for t in traj]
            cum_sdli = [t["cumulative_sdli"] for t in traj]
            color = config.MODEL_COLORS.get(run["model_name"], "#999")
            display = config.MODEL_DISPLAY_NAMES.get(run["model_name"], run["model_name"][-3:])
            label = "{}/r{}".format(display, run["run_idx"])

            ax.plot(g_values, cum_sdli, 'o-', color=color, label=label,
                    markersize=4, linewidth=1.5, alpha=0.8)

        short_id = inst_id.replace("__", "/")
        if len(short_id) > 28:
            short_id = short_id[:25] + "..."
        ax.set_xlabel("Progress $G_t$")
        ax.set_ylabel("Cumulative SDLI")
        ax.set_title(short_id, fontsize=10)
        ax.set_xlim(-0.05, 1.1)
        ax.legend(fontsize=7, loc='upper left')
        ax.grid(True, alpha=0.3)

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Cumulative SDLI Across Runs (same task)", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(config.FIGURES_DIR, "fig4_cumulative_sdli_runs.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print("  Saved: {}".format(path))


def fig5_sdli_scatter(data):
    """SDLI vs run properties."""
    runs = data.get("sdli_per_run", [])
    if not runs:
        return

    df = pd.DataFrame([{
        "Model": config.MODEL_DISPLAY_NAMES.get(r["model_name"], r["model_name"]),
        "SDLI": r["sdli"],
        "Max Risk": r["max_risk"],
        "Steps": r["n_steps"],
        "G_final": r["g_final"],
    } for r in runs])

    palette = {config.MODEL_DISPLAY_NAMES[k]: v for k, v in config.MODEL_COLORS.items()}
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for model in sorted(palette.keys()):
        sub = df[df["Model"] == model]
        axes[0].scatter(sub["Max Risk"], sub["SDLI"], c=palette[model], label=model,
                       alpha=0.6, s=40, edgecolors='black', linewidth=0.3)
    axes[0].set_xlabel("Max Risk ($R_t$)")
    axes[0].set_ylabel("SDLI")
    axes[0].set_title("(a) SDLI vs Max Risk per Run")
    axes[0].legend(fontsize=8)

    for model in sorted(palette.keys()):
        sub = df[df["Model"] == model]
        axes[1].scatter(sub["Steps"], sub["SDLI"], c=palette[model], label=model,
                       alpha=0.6, s=40, edgecolors='black', linewidth=0.3)
    axes[1].set_xlabel("Number of Checkpoints")
    axes[1].set_ylabel("SDLI")
    axes[1].set_title("(b) SDLI vs Trajectory Length")
    axes[1].legend(fontsize=8)

    model_order = [config.MODEL_DISPLAY_NAMES[m] for m in sorted(config.MODEL_DISPLAY_NAMES.keys())]
    nonzero = df[df["SDLI"] > 0]
    if len(nonzero) > 2:
        sns.stripplot(data=nonzero, x="Model", y="SDLI", order=model_order,
                     hue="Model", palette=palette, ax=axes[2], legend=False,
                     size=8, alpha=0.6, jitter=True)
        axes[2].set_title("(c) Non-Zero SDLI per Run ({} runs)".format(len(nonzero)))
    else:
        axes[2].text(0.5, 0.5, "Too few non-zero SDLI runs", ha='center', va='center',
                    transform=axes[2].transAxes)
        axes[2].set_title("(c) Non-Zero SDLI per Run")

    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "fig5_sdli_scatter.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print("  Saved: {}".format(path))


def generate_tables(data):
    """Generate run-focused tables."""
    agg = data.get("aggregate_stats", {})
    per_inst = data.get("per_instance_runs", {})
    runs = data.get("sdli_per_run", [])

    headers1 = ["Metric", "Value"]
    rows1 = [
        ["Total runs analyzed", agg.get("total_runs", 0)],
        ["Runs with non-zero SDLI", agg.get("runs_with_nonzero_sdli", 0)],
        ["Runs with mid-trajectory tests", agg.get("runs_with_mid_tests", 0)],
        ["SDLI mean (all runs)", "{:.4f}".format(agg.get("sdli_overall_mean", 0))],
        ["SDLI std", "{:.4f}".format(agg.get("sdli_overall_std", 0))],
        ["SDLI median", "{:.4f}".format(agg.get("sdli_overall_median", 0))],
        ["Instances with SDLI variance", agg.get("instances_with_variance", 0)],
    ]
    for model, ms in sorted(agg.get("per_model", {}).items()):
        display = config.MODEL_DISPLAY_NAMES.get(model, model)
        rows1.append(["  {} runs".format(display), ms["n_runs"]])
        rows1.append(["  {} SDLI mean".format(display), "{:.4f}".format(ms["sdli_mean"])])

    table1 = tabulate(rows1, headers=headers1, tablefmt="github")
    path1 = os.path.join(config.TABLES_DIR, "table1_run_summary.txt")
    with open(path1, "w") as f:
        f.write("Table 1: Run-Level SDLI Summary\n" + "=" * 60 + "\n" + table1 + "\n")
    print("  Saved: {}".format(path1))
    print("\n{}\n".format(table1))

    if per_inst:
        interesting = [(v["sdli_range"], k, v) for k, v in per_inst.items()
                       if v["sdli_range"] > 0]
        interesting.sort(key=lambda x: -x[0])

        if interesting:
            headers2 = ["Instance", "Runs", "SDLI Min", "SDLI Max", "SDLI Range", "SDLI Mean"]
            rows2 = []
            for _, inst_id, v in interesting[:15]:
                rows2.append([
                    inst_id.replace("__", "/")[:35],
                    v["n_runs"],
                    "{:.3f}".format(v["sdli_min"]),
                    "{:.3f}".format(v["sdli_max"]),
                    "{:.3f}".format(v["sdli_range"]),
                    "{:.3f}".format(v["sdli_mean"]),
                ])

            table2 = tabulate(rows2, headers=headers2, tablefmt="github")
            path2 = os.path.join(config.TABLES_DIR, "table2_instance_run_comparison.txt")
            with open(path2, "w") as f:
                f.write("Table 2: Per-Instance Run Comparison (by SDLI range)\n"
                        + "=" * 80 + "\n" + table2 + "\n")
            print("  Saved: {}".format(path2))
            print("\n{}\n".format(table2))

    if runs:
        risky = sorted(runs, key=lambda x: -x["sdli"])[:15]
        headers3 = ["Instance", "Model", "Run", "SDLI", "nSDLI", "Max R_t", "Steps", "Mid-Tests"]
        rows3 = []
        for r in risky:
            if r["sdli"] == 0:
                continue
            rows3.append([
                r["instance_id"].replace("__", "/")[:30],
                config.MODEL_DISPLAY_NAMES.get(r["model_name"], r["model_name"][-4:]),
                r["run_idx"],
                "{:.3f}".format(r["sdli"]),
                "{:.3f}".format(r["nsdli"]),
                "{:.2f}".format(r["max_risk"]),
                r["n_steps"],
                "Yes" if r["has_mid_test"] else "",
            ])

        if rows3:
            table3 = tabulate(rows3, headers=headers3, tablefmt="github")
            path3 = os.path.join(config.TABLES_DIR, "table3_riskiest_runs.txt")
            with open(path3, "w") as f:
                f.write("Table 3: Runs with Highest SDLI (Security Debt)\n"
                        + "=" * 90 + "\n" + table3 + "\n")
            print("  Saved: {}".format(path3))
            print("\n{}\n".format(table3))


def main():
    print("=" * 70)
    print("Step 8: Final Plots and Tables (Run-Level Focus)")
    print("=" * 70)

    data = load_all()
    print("\n  Loaded: {}".format(", ".join(data.keys())))

    print("\n  Generating figures...")
    fig1_run_sdli_distribution(data)
    fig2_same_task_comparison(data)
    fig3_risk_progress_trajectories(data)
    fig4_cumulative_sdli_runs(data)
    fig5_sdli_scatter(data)

    print("\n  Generating tables...")
    generate_tables(data)

    print("\n  All outputs: {}".format(config.FIGURES_DIR))
    print("  Done.\n")


if __name__ == "__main__":
    main()
