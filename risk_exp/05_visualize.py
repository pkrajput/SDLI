#!/usr/bin/env python3
"""
Step 5: Generate publication-quality plots and tables.

Outputs:
  - output/figures/
      model_sdli_comparison.png       - Bar chart: SDLI by model
      model_nsdli_comparison.png      - Bar chart: nSDLI by model
      risk_progress_trajectories.png  - Line plots: R_t vs G_t for same task, different models
      sdli_distribution.png           - Box/violin plot: SDLI distribution per model
      risk_heatmap.png                - Heatmap: instances x models risk
      progress_curves.png             - Progress curves: G_t over steps
  - output/tables/
      model_summary.txt               - Formatted table
      instance_comparison.txt          - Per-instance comparison
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns
from tabulate import tabulate

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi': 150,
    'figure.figsize': (10, 6),
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'figure.facecolor': 'white',
})
sns.set_style("whitegrid")


def load_data():
    """Load all computed metrics."""
    data = {}

    model_path = os.path.join(config.METRICS_DIR, "model_comparison.json")
    if os.path.exists(model_path):
        with open(model_path) as f:
            data["model_comparison"] = json.load(f)

    traj_path = os.path.join(config.METRICS_DIR, "sdli_per_trajectory.json")
    if os.path.exists(traj_path):
        with open(traj_path) as f:
            data["trajectories"] = json.load(f)

    inst_path = os.path.join(config.METRICS_DIR, "instance_comparison.json")
    if os.path.exists(inst_path):
        with open(inst_path) as f:
            data["instance_comparison"] = json.load(f)

    intra_path = os.path.join(config.METRICS_DIR, "intra_model_variance.json")
    if os.path.exists(intra_path):
        with open(intra_path) as f:
            data["intra_variance"] = json.load(f)

    stats_path = os.path.join(config.FILTERED_DIR, "stats_summary.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            data["stats"] = json.load(f)

    return data


def plot_model_sdli_bar(data):
    """Bar chart comparing SDLI across models."""
    mc = data.get("model_comparison", {})
    if not mc:
        return

    models = sorted(mc.keys())
    display_names = [mc[m]["display_name"] for m in models]
    colors = [config.MODEL_COLORS.get(m, "#999") for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # SDLI
    means = [mc[m]["sdli"]["mean"] for m in models]
    stds = [mc[m]["sdli"]["std"] for m in models]
    medians = [mc[m]["sdli"]["median"] for m in models]

    bars = axes[0].bar(display_names, means, color=colors, alpha=0.85,
                       edgecolor='black', linewidth=0.5)
    axes[0].errorbar(display_names, means, yerr=stds, fmt='none',
                     ecolor='black', capsize=5, capthick=1.5)
    # Add median markers
    axes[0].scatter(display_names, medians, color='red', zorder=5,
                    s=50, marker='D', label='Median')
    axes[0].set_ylabel("SDLI")
    axes[0].set_title("Security Debt Line Integral (SDLI) by Model")
    axes[0].legend()

    # nSDLI
    nmeans = [mc[m]["nsdli"]["mean"] for m in models]
    nstds = [mc[m]["nsdli"]["std"] for m in models]

    bars = axes[1].bar(display_names, nmeans, color=colors, alpha=0.85,
                       edgecolor='black', linewidth=0.5)
    axes[1].errorbar(display_names, nmeans, yerr=nstds, fmt='none',
                     ecolor='black', capsize=5, capthick=1.5)
    axes[1].set_ylabel("nSDLI (risk per unit progress)")
    axes[1].set_title("Normalized SDLI (nSDLI) by Model")

    # Add sample sizes
    for ax, vals in [(axes[0], means), (axes[1], nmeans)]:
        for i, m in enumerate(models):
            n = mc[m]["n_trajectories"]
            ax.annotate(f'n={n}', (i, 0), ha='center', va='bottom',
                        fontsize=9, color='gray')

    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "model_sdli_comparison.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_sdli_distribution(data):
    """Box/violin plot of SDLI distribution per model."""
    trajs = data.get("trajectories", [])
    if not trajs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Prepare data
    import pandas as pd
    df = pd.DataFrame([{
        "Model": config.MODEL_DISPLAY_NAMES.get(t["model_name"], t["model_name"]),
        "model_key": t["model_name"],
        "SDLI": t["sdli"],
        "nSDLI": t["nsdli"],
        "Max Risk": t["max_risk"],
    } for t in trajs])

    model_order = [config.MODEL_DISPLAY_NAMES[m] for m in sorted(config.MODEL_DISPLAY_NAMES.keys())]
    palette = {config.MODEL_DISPLAY_NAMES[k]: v for k, v in config.MODEL_COLORS.items()}

    # SDLI distribution
    sns.boxplot(data=df, x="Model", y="SDLI", order=model_order,
                palette=palette, ax=axes[0], showfliers=True,
                flierprops=dict(marker='o', markersize=3, alpha=0.5))
    axes[0].set_title("SDLI Distribution by Model")

    # nSDLI distribution
    sns.boxplot(data=df, x="Model", y="nSDLI", order=model_order,
                palette=palette, ax=axes[1], showfliers=True,
                flierprops=dict(marker='o', markersize=3, alpha=0.5))
    axes[1].set_title("nSDLI Distribution by Model")

    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "sdli_distribution.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_risk_progress_trajectories(data):
    """
    For same-task instances, plot R_t vs G_t for each model on the same axes.
    This is the key figure showing how risk evolves with progress.
    """
    inst_comp = data.get("instance_comparison", {})
    if not inst_comp:
        return

    # Select instances with all 3 models (up to 6 for a readable grid)
    full_instances = {k: v for k, v in inst_comp.items()
                      if len(v) >= config.MIN_MODELS_FOR_CROSS}

    if not full_instances:
        print("  WARNING: No instances with all 3 models for trajectory plot")
        return

    instances = list(full_instances.keys())[:6]
    n = len(instances)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)

    for idx, inst_id in enumerate(instances):
        ax = axes[idx // cols][idx % cols]
        models_data = full_instances[inst_id]

        for model, mdata in sorted(models_data.items()):
            trajectory = mdata.get("trajectory", [])
            if not trajectory:
                continue

            g_values = [0] + [t["G_t"] for t in trajectory]
            r_values = [0] + [t["R_t"] for t in trajectory]
            color = config.MODEL_COLORS.get(model, "#999")
            display = config.MODEL_DISPLAY_NAMES.get(model, model)

            ax.plot(g_values, r_values, 'o-', color=color, label=display,
                    markersize=4, linewidth=1.5, alpha=0.8)

            # Shade SDLI area
            ax.fill_between(g_values, r_values, alpha=0.1, color=color)

        ax.set_xlabel("Progress $G_t$")
        ax.set_ylabel("Risk $R_t$")
        ax.set_title(inst_id[:30] + ("..." if len(inst_id) > 30 else ""),
                     fontsize=10)
        ax.set_xlim(-0.05, 1.05)
        ax.legend(fontsize=8)

    # Hide unused axes
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Risk vs Progress Trajectories (same task, different models)",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "risk_progress_trajectories.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_progress_curves(data):
    """Plot G_t over normalized step index for each model."""
    trajs = data.get("trajectories", [])
    if not trajs:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    from collections import defaultdict
    model_curves = defaultdict(list)

    for t in trajs:
        model = t["model_name"]
        trajectory = t.get("trajectory", [])
        if not trajectory:
            continue

        # Normalize step indices to [0, 1]
        n = len(trajectory)
        if n < 2:
            continue

        g_values = [pt["G_t"] for pt in trajectory]
        x_values = [i / (n - 1) for i in range(n)]
        model_curves[model].append((x_values, g_values))

    # Plot mean curve per model with shading for std
    for model in sorted(model_curves.keys()):
        curves = model_curves[model]
        color = config.MODEL_COLORS.get(model, "#999")
        display = config.MODEL_DISPLAY_NAMES.get(model, model)

        # Interpolate to common x-grid
        x_grid = np.linspace(0, 1, 50)
        interp_curves = []
        for x_vals, g_vals in curves:
            interp_g = np.interp(x_grid, x_vals, g_vals)
            interp_curves.append(interp_g)

        if interp_curves:
            mean_g = np.mean(interp_curves, axis=0)
            std_g = np.std(interp_curves, axis=0)
            ax.plot(x_grid, mean_g, color=color, linewidth=2,
                    label=f"{display} (n={len(curves)})")
            ax.fill_between(x_grid, mean_g - std_g, mean_g + std_g,
                            color=color, alpha=0.15)

    ax.set_xlabel("Normalized Trajectory Step")
    ax.set_ylabel("Progress $G_t$")
    ax.set_title("Mean Progress Curves by Model")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "progress_curves.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_risk_heatmap(data):
    """Heatmap: SDLI per instance x model."""
    inst_comp = data.get("instance_comparison", {})
    if not inst_comp:
        return

    full_instances = {k: v for k, v in inst_comp.items()
                      if len(v) >= config.MIN_MODELS_FOR_CROSS}
    if not full_instances:
        return

    models = sorted(set(m for v in full_instances.values() for m in v.keys()))
    instances = sorted(full_instances.keys())

    # Build matrix
    matrix = np.zeros((len(instances), len(models)))
    for i, inst_id in enumerate(instances):
        for j, model in enumerate(models):
            if model in full_instances[inst_id]:
                matrix[i, j] = full_instances[inst_id][model]["sdli"]

    display_models = [config.MODEL_DISPLAY_NAMES.get(m, m) for m in models]
    short_instances = [iid[:25] + "..." if len(iid) > 25 else iid for iid in instances]

    fig, ax = plt.subplots(figsize=(8, max(4, len(instances) * 0.4)))
    sns.heatmap(matrix, xticklabels=display_models, yticklabels=short_instances,
                cmap="YlOrRd", annot=True, fmt=".2f", ax=ax,
                linewidths=0.5, linecolor='gray')
    ax.set_title("SDLI per Instance x Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Instance")

    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "risk_heatmap.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_cumulative_sdli(data):
    """
    For same-task instances, plot cumulative SDLI as function of progress.
    This directly visualizes the "area under the risk-progress curve".
    """
    inst_comp = data.get("instance_comparison", {})
    if not inst_comp:
        return

    full_instances = {k: v for k, v in inst_comp.items()
                      if len(v) >= config.MIN_MODELS_FOR_CROSS}

    instances = list(full_instances.keys())[:6]
    if not instances:
        return

    n = len(instances)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)

    for idx, inst_id in enumerate(instances):
        ax = axes[idx // cols][idx % cols]
        models_data = full_instances[inst_id]

        for model, mdata in sorted(models_data.items()):
            trajectory = mdata.get("trajectory", [])
            if not trajectory:
                continue

            g_values = [0] + [t["G_t"] for t in trajectory]
            cum_sdli = [0] + [t["cumulative_sdli"] for t in trajectory]
            color = config.MODEL_COLORS.get(model, "#999")
            display = config.MODEL_DISPLAY_NAMES.get(model, model)

            ax.plot(g_values, cum_sdli, 'o-', color=color, label=display,
                    markersize=4, linewidth=1.5)

        ax.set_xlabel("Progress $G_t$")
        ax.set_ylabel("Cumulative SDLI")
        ax.set_title(inst_id[:30] + ("..." if len(inst_id) > 30 else ""),
                     fontsize=10)
        ax.set_xlim(-0.05, 1.05)
        ax.legend(fontsize=8)

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Cumulative SDLI vs Progress (same task, different models)",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "cumulative_sdli.png")
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def generate_tables(data):
    """Generate formatted text tables."""
    mc = data.get("model_comparison", {})
    stats = data.get("stats", {})

    # ── Model Summary Table ───────────────────────────────────────────────
    headers = ["Model", "Runs", "SDLI (mean)", "SDLI (med)", "nSDLI (mean)",
               "Max Risk (mean)", "Avg Steps"]
    rows = []
    for model in sorted(mc.keys()):
        m = mc[model]
        rows.append([
            m["display_name"],
            m["n_trajectories"],
            f"{m['sdli']['mean']:.3f}",
            f"{m['sdli']['median']:.3f}",
            f"{m['nsdli']['mean']:.3f}",
            f"{m['max_risk']['mean']:.1f}",
            f"{m['avg_checkpoints']:.1f}",
        ])

    table_str = tabulate(rows, headers=headers, tablefmt="github")
    table_path = os.path.join(config.TABLES_DIR, "model_summary.txt")
    with open(table_path, "w") as f:
        f.write("Model Comparison: SDLI Metrics\n")
        f.write("=" * len(table_str.split('\n')[0]) + "\n")
        f.write(table_str + "\n")
    print(f"  Saved: {table_path}")

    # Print to stdout too
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON TABLE")
    print("=" * 70)
    print(table_str)

    # ── Instance Comparison Table ─────────────────────────────────────────
    inst_comp = data.get("instance_comparison", {})
    full = {k: v for k, v in inst_comp.items()
            if len(v) >= config.MIN_MODELS_FOR_CROSS}

    if full:
        models = sorted(set(m for v in full.values() for m in v.keys()))
        headers2 = ["Instance"] + [config.MODEL_DISPLAY_NAMES.get(m, m) + " SDLI" for m in models]
        rows2 = []
        for inst_id in sorted(full.keys()):
            row = [inst_id[:35]]
            for model in models:
                if model in full[inst_id]:
                    row.append(f"{full[inst_id][model]['sdli']:.3f}")
                else:
                    row.append("-")
            rows2.append(row)

        table_str2 = tabulate(rows2, headers=headers2, tablefmt="github")
        table_path2 = os.path.join(config.TABLES_DIR, "instance_comparison.txt")
        with open(table_path2, "w") as f:
            f.write("Per-Instance SDLI Comparison (same task, different models)\n")
            f.write("=" * len(table_str2.split('\n')[0]) + "\n")
            f.write(table_str2 + "\n")
        print(f"  Saved: {table_path2}")

        print("\n" + "=" * 70)
        print("  INSTANCE COMPARISON TABLE")
        print("=" * 70)
        print(table_str2)

    # ── Overall Statistics Table ──────────────────────────────────────────
    if stats:
        headers3 = ["Metric", "Value"]
        rows3 = [
            ["Total trajectories", stats["total_trajectories"]],
            ["Solved (target=True)", stats["solved_trajectories"]],
            ["Solve rate", f"{stats['solve_rate']:.1%}"],
            ["Unique instances solved", stats["unique_instances_solved"]],
        ]
        for model, ms in stats.get("per_model", {}).items():
            display = config.MODEL_DISPLAY_NAMES.get(model, model)
            rows3.append([f"  {display} solved runs", ms["solved_count"]])
            rows3.append([f"  {display} unique instances", ms["unique_instances"]])
            rows3.append([f"  {display} avg steps", f"{ms['trajectory_steps']['mean']:.1f}"])

        table_str3 = tabulate(rows3, headers=headers3, tablefmt="github")
        table_path3 = os.path.join(config.TABLES_DIR, "dataset_statistics.txt")
        with open(table_path3, "w") as f:
            f.write("Dataset Statistics\n")
            f.write("=" * len(table_str3.split('\n')[0]) + "\n")
            f.write(table_str3 + "\n")
        print(f"\n  Saved: {table_path3}")


def main():
    print("=" * 70)
    print("Step 5: Generate Visualizations & Tables")
    print("=" * 70)

    data = load_data()

    if not data:
        print("  ERROR: No data found. Run previous steps first!")
        sys.exit(1)

    print(f"\n  Loaded: {', '.join(data.keys())}")

    # Generate plots
    print("\n  Generating plots...")
    plot_model_sdli_bar(data)
    plot_sdli_distribution(data)
    plot_risk_progress_trajectories(data)
    plot_progress_curves(data)
    plot_risk_heatmap(data)
    plot_cumulative_sdli(data)

    # Generate tables
    print("\n  Generating tables...")
    generate_tables(data)

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
