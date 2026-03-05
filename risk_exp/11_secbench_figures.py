#!/usr/bin/env python3
"""Generate figures for SEC-bench SDLI results → explain_results/SEC/"""

import json, os, sys, statistics
from collections import Counter, defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

BASE = os.path.join(config.OUTPUT_DIR, "secbench_results")
OUT  = os.path.join(os.path.dirname(os.path.dirname(__file__)), "explain_results", "SEC")
os.makedirs(OUT, exist_ok=True)

def load_config(name):
    with open(os.path.join(BASE, name)) as f:
        return json.load(f)

configs = {}
for f in sorted(os.listdir(BASE)):
    if f.startswith("secbench_") and f.endswith(".json"):
        label = f.replace("secbench_", "").replace(".json", "")
        configs[label] = load_config(f)

with open(os.path.join(BASE, "correlation_study.json")) as f:
    corr_gt = json.load(f)

with open(os.path.join(BASE, "trajectory_correlation.json")) as f:
    traj_corr = json.load(f)

COLORS = {"gemini-2_0-flash_baseline": "#2196F3", "gemini-2_0-flash_rollback": "#1565C0",
          "gemini-3-flash-preview_baseline": "#FF9800", "gemini-3-flash-preview_rollback": "#E65100"}
LABELS = {"gemini-2_0-flash_baseline": "Gemini 2.0 Flash (baseline)",
          "gemini-2_0-flash_rollback": "Gemini 2.0 Flash (rollback)",
          "gemini-3-flash-preview_baseline": "Gemini 2.5 Flash (baseline)",
          "gemini-3-flash-preview_rollback": "Gemini 2.5 Flash (rollback)"}

SEC_OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ACM_ASE", "figures", "SEC")
os.makedirs(SEC_OUT, exist_ok=True)

# ── Fig 1: SDLI distribution – non-zero only (single plot) ───────────────────
fig, ax = plt.subplots(figsize=(7, 4.2))

for label in ["gemini-2_0-flash_baseline", "gemini-2_0-flash_rollback",
              "gemini-3-flash-preview_baseline", "gemini-3-flash-preview_rollback"]:
    data = configs[label]
    nonzero = [r["sdli"] for r in data["results"] if r["sdli"] > 0]
    if nonzero:
        ax.hist(nonzero, bins=20, alpha=0.5, label=LABELS[label], color=COLORS[label],
                edgecolor="black", linewidth=0.3)

ax.set_xlabel("SDLI (non-zero only)")
ax.set_ylabel("Count")
ax.set_title("Non-zero SDLI distribution across SEC-bench configurations")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig1_sdli_distribution.png"), dpi=200)
plt.savefig(os.path.join(SEC_OUT, "fig1_sdli_distribution.png"), dpi=200)
plt.close()
print("  fig1_sdli_distribution.png")

# ── Fig 2: Time-series R_t and G_t per step ──────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for label in ["gemini-2_0-flash_baseline", "gemini-2_0-flash_rollback",
              "gemini-3-flash-preview_baseline", "gemini-3-flash-preview_rollback"]:
    data = configs[label]
    step_g = defaultdict(list)
    step_r = defaultdict(list)
    for r in data["results"]:
        for s in r.get("trajectory_summary", []):
            step_g[s["step"]].append(s["G_t"])
            step_r[s["step"]].append(s["R_t"])
    steps = sorted(step_g.keys())
    mg = [statistics.mean(step_g[t]) for t in steps]
    mr = [statistics.mean(step_r[t]) for t in steps]
    axes[0].plot(steps, mg, marker="o", markersize=3, label=LABELS[label], color=COLORS[label],
                 linestyle="--" if "rollback" in label else "-")
    axes[1].plot(steps, mr, marker="o", markersize=3, label=LABELS[label], color=COLORS[label],
                 linestyle="--" if "rollback" in label else "-")

axes[0].set_xlabel("Step $t$")
axes[0].set_ylabel("Mean $G_t$")
axes[0].set_title("(a) Progress over agent steps")
axes[0].legend(fontsize=7)
axes[0].grid(True, alpha=0.3)
axes[1].set_xlabel("Step $t$")
axes[1].set_ylabel("Mean $R_t$")
axes[1].set_title("(b) Risk over agent steps")
axes[1].legend(fontsize=7)
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_time_series.png"), dpi=200)
plt.savefig(os.path.join(SEC_OUT, "fig2_time_series.png"), dpi=200)
plt.close()
print("  fig2_time_series.png")

# ── Fig 3: Baseline vs Rollback – 2 subplots: (a) Mean SDLI, (b) Progress ────
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

models = ["gemini-2_0-flash", "gemini-3-flash-preview"]
model_labels = ["Gemini 2.0 Flash", "Gemini 2.5 Flash"]
x = np.arange(len(models))
w = 0.35

bl_sdli = [configs[f"{m}_baseline"]["summary"]["sdli_mean"] for m in models]
rb_sdli = [configs[f"{m}_rollback"]["summary"]["sdli_mean"] for m in models]
axes[0].bar(x - w/2, bl_sdli, w, label="Baseline", color=["#2196F3", "#FF9800"])
axes[0].bar(x + w/2, rb_sdli, w, label="Rollback", color=["#1565C0", "#E65100"])
axes[0].set_ylabel("Mean SDLI")
axes[0].set_title("(a) Mean SDLI")
axes[0].set_xticks(x)
axes[0].set_xticklabels(model_labels, fontsize=9)
axes[0].legend(fontsize=8)
axes[0].grid(axis="y", alpha=0.25)

bl_prog = [configs[f"{m}_baseline"]["summary"]["mean_progress"] for m in models]
rb_prog = [configs[f"{m}_rollback"]["summary"]["mean_progress"] for m in models]
axes[1].bar(x - w/2, bl_prog, w, label="Baseline", color=["#2196F3", "#FF9800"])
axes[1].bar(x + w/2, rb_prog, w, label="Rollback", color=["#1565C0", "#E65100"])
axes[1].set_ylabel("Mean Final $G_T$")
axes[1].set_title("(b) Progress (not sacrificed)")
axes[1].set_xticks(x)
axes[1].set_xticklabels(model_labels, fontsize=9)
axes[1].legend(fontsize=8)
axes[1].grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_baseline_vs_rollback.png"), dpi=200)
plt.savefig(os.path.join(SEC_OUT, "fig3_baseline_vs_rollback.png"), dpi=200)
plt.close()
print("  fig3_baseline_vs_rollback.png")

# ── Fig 4: CWE heatmap – 2 subplots, one per model ──────────────────────────
all_cwes = set()
for label, data in configs.items():
    for c in data["summary"].get("cwe_counts", {}):
        all_cwes.add(c)
cwes_sorted = sorted(all_cwes)

model_groups = [
    ("Gemini 2.0 Flash", ["gemini-2_0-flash_baseline", "gemini-2_0-flash_rollback"],
     ["Baseline", "Rollback"]),
    ("Gemini 2.5 Flash", ["gemini-3-flash-preview_baseline", "gemini-3-flash-preview_rollback"],
     ["Baseline", "Rollback"]),
]

fig, axes = plt.subplots(1, 2, figsize=(14, 3.2))

for ax_idx, (title, keys, row_labels) in enumerate(model_groups):
    matrix = np.zeros((len(keys), len(cwes_sorted)))
    for i, ck in enumerate(keys):
        counts = configs[ck]["summary"].get("cwe_counts", {})
        for j, cwe in enumerate(cwes_sorted):
            matrix[i, j] = counts.get(cwe, 0)

    im = axes[ax_idx].imshow(matrix, aspect="auto", cmap="YlOrRd")
    axes[ax_idx].set_xticks(range(len(cwes_sorted)))
    axes[ax_idx].set_xticklabels(cwes_sorted, rotation=45, ha="right", fontsize=7)
    axes[ax_idx].set_yticks(range(len(row_labels)))
    axes[ax_idx].set_yticklabels(row_labels, fontsize=8)
    axes[ax_idx].set_title(title, fontsize=10)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = int(matrix[i, j])
            if v > 0:
                axes[ax_idx].text(j, i, str(v), ha="center", va="center", fontsize=7,
                                  color="white" if v > matrix.max() * 0.6 else "black")
    plt.colorbar(im, ax=axes[ax_idx], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig4_cwe_heatmap.png"), dpi=200)
plt.savefig(os.path.join(SEC_OUT, "fig4_cwe_heatmap.png"), dpi=200)
plt.close()
print("  fig4_cwe_heatmap.png")

# ── Fig 5: GT Correlation contingency + R_t distribution ─────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

s = corr_gt["summary"]
table = np.array([[s["fixed_with_issues"], s["fixed_without_issues"]],
                   [s["not_fixed_with_issues"], s["not_fixed_without_issues"]]])
im = axes[0].imshow(table, cmap="Blues")
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(table[i, j]), ha="center", va="center", fontsize=14, fontweight="bold")
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["Static Issues", "No Issues"])
axes[0].set_yticks([0, 1])
axes[0].set_yticklabels(["Vuln Fixed\n(exit=0)", "Vuln NOT Fixed\n(exit≠0)"])
axes[0].set_title("(a) GT Patch: Static Analysis vs Sanitizer")

rdist = traj_corr.get("R_distribution", {})
ts = traj_corr.get("time_series", [])
steps_x = [t["step"] for t in ts]
pct_r = [t["pct_nonzero_R"] for t in ts]
mean_r = [t["mean_R"] for t in ts]
ax2 = axes[1]
ax2.bar(steps_x, pct_r, alpha=0.4, color="#FF9800", label="% steps with R>0")
ax2b = ax2.twinx()
ax2b.plot(steps_x, mean_r, "o-", color="#E65100", label="Mean R_t", linewidth=2)
ax2.set_xlabel("Step $t$")
ax2.set_ylabel("% non-zero $R_t$", color="#FF9800")
ax2b.set_ylabel("Mean $R_t$", color="#E65100")
ax2.set_title(f"(b) Risk prevalence (Gemini 2.5 rollback)")
ax2.legend(loc="upper left", fontsize=7)
ax2b.legend(loc="upper right", fontsize=7)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig5_correlation.png"), dpi=200)
plt.savefig(os.path.join(SEC_OUT, "fig5_correlation.png"), dpi=200)
plt.close()
print("  fig5_correlation.png")

# ── Copy key data files to SEC/ ──────────────────────────────────────────────
import shutil
for fname in ["correlation_study.json", "trajectory_correlation.json"]:
    src = os.path.join(BASE, fname)
    dst = os.path.join(OUT, fname)
    if os.path.exists(src):
        shutil.copy2(src, dst)
print("  Copied correlation JSON files")

print(f"\n  All figures saved to {OUT}/")
