#!/usr/bin/env python3
"""
Step 4: Compute SDLI per-RUN and aggregate.

Focus: Each trajectory RUN is the primary unit of analysis.
  - Compare runs on the SAME task (same instance_id)
  - Runs by the same model on the same task show stochasticity
  - Runs by different models show systematic differences
  - This framing supports future work: constraining SDLI during agent execution

SDLI = Σ R_t · (G_t - G_{t-1})
nSDLI = SDLI / (G_T + ε)

Output:
  - output/metrics/sdli_per_run.json       (every run with full trajectory)
  - output/metrics/per_instance_runs.json   (runs grouped by instance for comparison)
  - output/metrics/aggregate_stats.json     (high-level stats)
"""

import json
import os
import sys
import statistics
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def compute_sdli_for_run(checkpoints_with_risk):
    """
    Compute SDLI for a single run.
    checkpoints_with_risk: sorted list of dicts with 'G_t' and 'risk_score'.
    """
    if not checkpoints_with_risk:
        return {"sdli": 0.0, "nsdli": 0.0, "n_steps": 0}

    cps = sorted(checkpoints_with_risk, key=lambda x: x["step_idx"])

    sdli = 0.0
    prev_g = 0.0
    trajectory = []

    for cp in cps:
        g_t = cp["G_t"]
        r_t = cp.get("risk_score", 0.0)
        delta_g = max(0, g_t - prev_g)

        contribution = r_t * delta_g
        sdli += contribution

        trajectory.append({
            "step_idx": cp["step_idx"],
            "G_t": g_t,
            "R_t": r_t,
            "delta_G": delta_g,
            "contribution": contribution,
            "cumulative_sdli": sdli,
            "type": cp.get("type", "unknown"),
            "test_passed": cp.get("test_passed", None),
            "test_total": cp.get("test_total", None),
            "cwe_ids": cp.get("cwe_ids", []),
            "cwe_breakdown": cp.get("cwe_breakdown", {}),
        })

        prev_g = g_t

    g_final = cps[-1]["G_t"]
    nsdli = sdli / (g_final + config.EPSILON)

    return {
        "sdli": sdli,
        "nsdli": nsdli,
        "g_final": g_final,
        "n_steps": len(cps),
        "max_risk": max((cp.get("risk_score", 0) for cp in cps), default=0),
        "mean_risk": statistics.mean(cp.get("risk_score", 0) for cp in cps) if cps else 0,
        "trajectory": trajectory,
    }


def main():
    print("=" * 70)
    print("Step 4: Compute SDLI (Per-Run Focus)")
    print("=" * 70)

    # Load risk scores
    scores_path = os.path.join(config.CODEQL_RESULTS_DIR, "risk_scores.json")
    if not os.path.exists(scores_path):
        print("ERROR: Run 03_run_codeql.py first!")
        sys.exit(1)
    with open(scores_path) as f:
        all_scores = json.load(f)

    # Load extraction index for progress data
    index_path = os.path.join(config.EXTRACTED_CODE_DIR, "extraction_index.json")
    with open(index_path) as f:
        extraction_index = json.load(f)

    # Build risk lookup: (instance, model, run, step) -> risk_score
    risk_lookup = {}
    for s in all_scores:
        key = (s["instance_id"], s["model_name"], s["run_idx"], s["step_idx"])
        risk_lookup[key] = s

    all_runs = []
    for entry in extraction_index:
        inst_id = entry["instance_id"]
        model = entry["model_name"]
        run_idx = entry["run_idx"]

        base_dir = os.path.join(
            config.EXTRACTED_CODE_DIR,
            inst_id.replace("/", "__"),
            model,
            f"run_{run_idx}"
        )
        progress_path = os.path.join(base_dir, "progress.json")
        if not os.path.exists(progress_path):
            continue

        with open(progress_path) as f:
            progress_data = json.load(f)

        checkpoints = []
        for cp in progress_data.get("checkpoints", []):
            step_idx = cp["step_idx"]
            key = (inst_id, model, run_idx, step_idx)

            risk_data = risk_lookup.get(key, {})
            merged = {
                "step_idx": step_idx,
                "G_t": cp["G_t"],
                "type": cp.get("type", "unknown"),
                "test_passed": cp.get("test_passed", None),
                "test_total": cp.get("test_total", None),
                "risk_score": risk_data.get("risk_score", 0.0),
                "risk_codeql": risk_data.get("risk_codeql", 0.0),
                "risk_bandit": risk_data.get("risk_bandit", 0.0),
                "cwe_ids": risk_data.get("cwe_ids", []),
                "cwe_breakdown": risk_data.get("cwe_breakdown", {}),
            }
            checkpoints.append(merged)

        if not checkpoints:
            continue

        result = compute_sdli_for_run(checkpoints)

        # Aggregate CWE sensitivity and per-CWE SDLI contribution
        run_cwes = set()
        cwe_sdli = defaultdict(float)
        for t in result.get("trajectory", []):
            step_cwes = t.get("cwe_ids", [])
            step_breakdown = t.get("cwe_breakdown", {})
            delta_g = t.get("delta_G", 0.0)
            run_cwes.update(step_cwes)
            for cwe in step_cwes:
                cwe_contrib = step_breakdown.get(cwe, {}).get("contribution", 0.0)
                cwe_sdli[cwe] += cwe_contrib * delta_g

        result.update({
            "instance_id": inst_id,
            "model_name": model,
            "run_idx": run_idx,
            "total_tests": entry.get("total_tests", progress_data.get("total_tests", 0)),
            "has_mid_test": entry.get("has_mid_test", False),
            "n_test_checkpoints": entry.get("n_test_checkpoints", 0),
            "sensitive_cwes": sorted(run_cwes),
            "cwe_sdli_contribution": dict(cwe_sdli),
        })
        all_runs.append(result)

    # Save per-run results
    runs_path = os.path.join(config.METRICS_DIR, "sdli_per_run.json")
    with open(runs_path, "w") as f:
        json.dump(all_runs, f, indent=2)
    print(f"\n  Total runs with SDLI: {len(all_runs)}")
    print(f"  Saved -> {runs_path}")

    # ── Group runs by instance (for run comparison) ───────────────────────
    instance_runs = defaultdict(list)
    for r in all_runs:
        instance_runs[r["instance_id"]].append(r)

    # For each instance, compute run-level statistics
    per_instance = {}
    for inst_id, runs in instance_runs.items():
        sdlis = [r["sdli"] for r in runs]
        per_instance[inst_id] = {
            "n_runs": len(runs),
            "models": list(set(r["model_name"] for r in runs)),
            "sdli_values": sdlis,
            "sdli_mean": statistics.mean(sdlis),
            "sdli_std": statistics.stdev(sdlis) if len(sdlis) > 1 else 0,
            "sdli_min": min(sdlis),
            "sdli_max": max(sdlis),
            "sdli_range": max(sdlis) - min(sdlis),
            "runs": [{
                "model_name": r["model_name"],
                "run_idx": r["run_idx"],
                "sdli": r["sdli"],
                "nsdli": r["nsdli"],
                "max_risk": r["max_risk"],
                "mean_risk": r["mean_risk"],
                "has_mid_test": r["has_mid_test"],
                "n_steps": r["n_steps"],
                "g_final": r["g_final"],
                "trajectory": r["trajectory"],
            } for r in runs],
        }

    inst_path = os.path.join(config.METRICS_DIR, "per_instance_runs.json")
    with open(inst_path, "w") as f:
        json.dump(per_instance, f, indent=2)
    print(f"  Instances: {len(per_instance)}")
    print(f"  Saved -> {inst_path}")

    # ── Aggregate stats ───────────────────────────────────────────────────
    all_sdlis = [r["sdli"] for r in all_runs]
    runs_with_risk = [r for r in all_runs if r["sdli"] > 0]
    runs_with_midtest = [r for r in all_runs if r["has_mid_test"]]

    aggregate = {
        "total_runs": len(all_runs),
        "runs_with_nonzero_sdli": len(runs_with_risk),
        "runs_with_mid_tests": len(runs_with_midtest),
        "sdli_overall_mean": statistics.mean(all_sdlis) if all_sdlis else 0,
        "sdli_overall_std": statistics.stdev(all_sdlis) if len(all_sdlis) > 1 else 0,
        "sdli_overall_median": statistics.median(all_sdlis) if all_sdlis else 0,
        "instances_with_variance": sum(
            1 for v in per_instance.values() if v["sdli_range"] > 0
        ),
    }

    # Per-model breakdown (secondary, not the main focus)
    model_runs = defaultdict(list)
    for r in all_runs:
        model_runs[r["model_name"]].append(r["sdli"])
    aggregate["per_model"] = {
        model: {
            "n_runs": len(sdlis),
            "sdli_mean": statistics.mean(sdlis),
            "sdli_std": statistics.stdev(sdlis) if len(sdlis) > 1 else 0,
        }
        for model, sdlis in model_runs.items()
    }

    agg_path = os.path.join(config.METRICS_DIR, "aggregate_stats.json")
    with open(agg_path, "w") as f:
        json.dump(aggregate, f, indent=2)

    # Print summary
    print(f"\n" + "-" * 70)
    print(f"  RUN-LEVEL SDLI SUMMARY")
    print(f"-" * 70)
    print(f"  Total runs analyzed:        {aggregate['total_runs']}")
    print(f"  Runs with non-zero SDLI:    {aggregate['runs_with_nonzero_sdli']}")
    print(f"  Runs with mid-trajectory tests: {aggregate['runs_with_mid_tests']}")
    print(f"  SDLI overall:  mean={aggregate['sdli_overall_mean']:.4f}, "
          f"std={aggregate['sdli_overall_std']:.4f}, "
          f"median={aggregate['sdli_overall_median']:.4f}")
    print(f"  Instances with SDLI variance: {aggregate['instances_with_variance']}")

    # Show instances with the most interesting run variation
    print(f"\n  Top instances by SDLI range across runs:")
    sorted_inst = sorted(per_instance.items(), key=lambda x: -x[1]["sdli_range"])
    for inst_id, v in sorted_inst[:10]:
        if v["sdli_range"] > 0:
            runs_str = ", ".join(
                f"{config.MODEL_DISPLAY_NAMES.get(r['model_name'], r['model_name'][-3:])}"
                f"/r{r['run_idx']}={r['sdli']:.3f}"
                for r in sorted(v["runs"], key=lambda x: x["sdli"])
            )
            print(f"    {inst_id[:35]:35s} range={v['sdli_range']:.3f} "
                  f"({v['n_runs']} runs): {runs_str}")

    # Show runs with mid-trajectory test progress
    print(f"\n  Runs with richest test-based progress:")
    rich_runs = sorted(runs_with_midtest, key=lambda x: -x["n_test_checkpoints"])
    for r in rich_runs[:5]:
        curve = [(t["G_t"], t["R_t"]) for t in r["trajectory"]]
        curve_str = " -> ".join(f"({g:.2f},{r_:.2f})" for g, r_ in curve)
        print(f"    {r['instance_id'][:30]}/{r['model_name'][-3:]}/r{r['run_idx']}: "
              f"SDLI={r['sdli']:.3f}, {r['n_test_checkpoints']} test runs")
        print(f"      (G_t,R_t): {curve_str}")

    print(f"\n  Saved -> {agg_path}")
    print("  Done.\n")


if __name__ == "__main__":
    main()
