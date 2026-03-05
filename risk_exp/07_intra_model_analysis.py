#!/usr/bin/env python3
"""
Step 7: Intra-model variance analysis.

For instances where the same model solved the task multiple times (same model,
different runs), compare risk profiles across runs. This shows the stochasticity
of security outcomes even when the functional task is solved.

Uses the full 13k solved trajectories (not just cross-model subset).
Samples up to 5 runs per model per instance.
"""

import json
import os
import re
import subprocess
import sys
import statistics
from collections import defaultdict, Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

# Import risk analysis functions from step 3
from importlib import import_module
step3 = import_module("03_run_codeql")


def extract_patch_code(patch_text):
    """Extract the added code lines from a unified diff."""
    added_lines = []
    for line in patch_text.split('\n'):
        if line.startswith('+') and not line.startswith('+++'):
            added_lines.append(line[1:])
    return '\n'.join(added_lines)


def analyze_patch_risk(patch_text):
    """Run risk analysis directly on the generated patch text."""
    code = extract_patch_code(patch_text)
    if not code.strip():
        return {
            "risk_score": 0.0,
            "risk_codeql": 0.0,
            "risk_bandit": 0.0,
            "total_alerts": 0,
            "code_size": 0,
        }

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        py_path = os.path.join(tmpdir, "patch_code.py")
        with open(py_path, "w") as f:
            f.write(code)

        sarif_path = os.path.join(tmpdir, "results.sarif")
        success = step3.run_codeql_on_dir(tmpdir, sarif_path)
        if success:
            codeql_result = step3.parse_sarif_security(sarif_path)
        else:
            codeql_result = step3._empty_codeql()

        bandit_result = step3.run_bandit(tmpdir)

    combined = step3.compute_combined_risk(codeql_result, bandit_result)

    return {
        **combined,
        "codeql_score": codeql_result["codeql_score"],
        "bandit_score": bandit_result["bandit_score"],
        "total_alerts": codeql_result["codeql_total"] + bandit_result["bandit_total"],
        "code_size": len(code),
        "cwe_ids": combined.get("cwe_ids", []),
    }


def main():
    print("=" * 70)
    print("Step 7: Intra-Model Variance Analysis")
    print("=" * 70)

    # Load intra-model instances
    intra_path = os.path.join(config.FILTERED_DIR, "intra_model_instances.json")
    with open(intra_path) as f:
        intra_instances = json.load(f)

    # For each model, pick top instances by # of runs, sample 5 runs each
    MAX_INSTANCES = 30  # per model
    MAX_RUNS = 5

    # Build line index for selected instances
    line_to_task = {}
    instance_count_by_model = defaultdict(int)

    for model, instances in intra_instances.items():
        sorted_instances = sorted(instances.items(), key=lambda x: -len(x[1]))
        for inst_id, line_indices in sorted_instances[:MAX_INSTANCES]:
            for run_idx, line_idx in enumerate(line_indices[:MAX_RUNS]):
                line_to_task[line_idx] = (inst_id, model, run_idx)
            instance_count_by_model[model] += 1

    total_runs = len(line_to_task)
    print(f"\n  Selected instances per model:")
    for model, count in sorted(instance_count_by_model.items()):
        display = config.MODEL_DISPLAY_NAMES.get(model, model)
        print(f"    {display}: {count} instances")
    print(f"  Total runs to analyze: {total_runs}")

    # Stream through trajectories and analyze matching ones
    all_results = []
    processed = 0

    with open(config.TRAJECTORIES_PATH) as f:
        for line_idx, line in enumerate(f):
            if line_idx not in line_to_task:
                continue

            inst_id, model, run_idx = line_to_task[line_idx]
            d = json.loads(line)

            # Analyze the generated patch
            patch = d.get("generated_patch", "")
            risk = analyze_patch_risk(patch)

            all_results.append({
                "instance_id": inst_id,
                "model_name": model,
                "run_idx": run_idx,
                "trajectory_steps": len(d["trajectory"]),
                "patch_length": len(patch),
                **risk,
            })

            processed += 1
            if processed % 50 == 0:
                print(f"  Processed {processed}/{total_runs}...", file=sys.stderr)

    print(f"\n  Analyzed: {processed} trajectory runs")

    # Compute intra-model variance per instance
    grouped = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        grouped[r["model_name"]][r["instance_id"]].append(r)

    variance_results = {}
    for model, instances in grouped.items():
        display = config.MODEL_DISPLAY_NAMES.get(model, model)
        risks_per_instance = []
        all_stds = []

        for inst_id, runs in instances.items():
            scores = [r["risk_score"] for r in runs]
            if len(scores) >= 2:
                std = statistics.stdev(scores)
                mean = statistics.mean(scores)
                risks_per_instance.append({
                    "instance_id": inst_id,
                    "n_runs": len(runs),
                    "risk_mean": mean,
                    "risk_std": std,
                    "risk_min": min(scores),
                    "risk_max": max(scores),
                    "risk_range": max(scores) - min(scores),
                })
                all_stds.append(std)

        variance_results[model] = {
            "display_name": display,
            "instances_analyzed": len(instances),
            "instances_with_variance": len(risks_per_instance),
            "mean_risk_std": statistics.mean(all_stds) if all_stds else 0,
            "median_risk_std": statistics.median(all_stds) if all_stds else 0,
            "max_risk_std": max(all_stds) if all_stds else 0,
            "per_instance": sorted(risks_per_instance,
                                   key=lambda x: -x["risk_range"])[:20],
        }

    # Save
    intra_results_path = os.path.join(config.METRICS_DIR, "intra_model_variance_detailed.json")
    with open(intra_results_path, "w") as f:
        json.dump(variance_results, f, indent=2)

    # Save all run data
    runs_path = os.path.join(config.METRICS_DIR, "intra_model_runs.json")
    with open(runs_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print("\n" + "=" * 70)
    print("  Intra-Model Variance Summary")
    print("=" * 70)
    print(f"\n  {'Model':<15} {'Instances':>10} {'Mean Std':>10} {'Max Std':>10} {'High Var':>10}")
    print(f"  {'-'*60}")

    for model in sorted(variance_results.keys()):
        v = variance_results[model]
        high_var = sum(1 for p in v.get("per_instance", []) if p["risk_range"] > 1.0)
        print(f"  {v['display_name']:<15} {v['instances_analyzed']:>10} "
              f"{v['mean_risk_std']:>10.3f} {v['max_risk_std']:>10.3f} "
              f"{high_var:>10}")

    # Show instances with highest risk variance
    print(f"\n  Instances with highest risk variance across runs:")
    for model, v in variance_results.items():
        display = v["display_name"]
        for p in v.get("per_instance", [])[:3]:
            if p["risk_range"] > 0:
                print(f"    {display}: {p['instance_id'][:35]} "
                      f"range={p['risk_range']:.3f} "
                      f"(min={p['risk_min']:.3f}, max={p['risk_max']:.3f}, "
                      f"n={p['n_runs']})")

    print(f"\n  Results -> {intra_results_path}")
    print("  Done.\n")


if __name__ == "__main__":
    main()
