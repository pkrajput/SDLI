#!/usr/bin/env python3
"""
Step 1: Filter trajectories (target=True) and compute statistics.

Outputs:
  - output/filtered/solved_index.jsonl   (lightweight index: instance_id, model, steps, patch_len)
  - output/filtered/cross_model_instances.json  (instances solved by all 3 models)
  - output/filtered/stats_summary.json   (aggregate statistics)
  - stdout: summary tables

Design:
  We stream the 80k-line JSONL to avoid memory issues.
  Only metadata is kept in memory; full trajectories are NOT loaded.
"""

import json
import sys
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def stream_filter():
    """Stream through trajectories, filtering target=True and collecting metadata."""
    solved = []
    model_counts = defaultdict(int)
    instance_models = defaultdict(lambda: defaultdict(list))  # instance -> model -> [indices]
    total = 0
    skipped = 0

    with open(config.TRAJECTORIES_PATH, "r") as f:
        for line_idx, line in enumerate(f):
            total += 1
            d = json.loads(line)
            if not d["target"]:
                skipped += 1
                continue

            meta = {
                "line_idx": line_idx,
                "instance_id": d["instance_id"],
                "model_name": d["model_name"],
                "trajectory_steps": len(d["trajectory"]),
                "patch_length": len(d.get("generated_patch", "")),
                "exit_status": d.get("exit_status", ""),
                "n_ai_steps": sum(1 for s in d["trajectory"] if s["role"] == "ai"),
                "n_user_steps": sum(1 for s in d["trajectory"] if s["role"] == "user" and s.get("text")),
            }
            solved.append(meta)
            model_counts[d["model_name"]] += 1
            instance_models[d["instance_id"]][d["model_name"]].append(line_idx)

            if total % 10000 == 0:
                print(f"  Processed {total} lines, {len(solved)} solved so far...", file=sys.stderr)

    return solved, model_counts, instance_models, total, skipped


def identify_cross_model(instance_models):
    """Find instances solved by all 3 models (or >= MIN_MODELS_FOR_CROSS)."""
    cross = {}
    for inst_id, models_dict in instance_models.items():
        if len(models_dict) >= config.MIN_MODELS_FOR_CROSS:
            cross[inst_id] = {
                model: line_indices[:config.MAX_RUNS_PER_INSTANCE_MODEL]
                for model, line_indices in models_dict.items()
            }
    return cross


def identify_intra_model(instance_models):
    """Find instances with multiple runs by same model (for variance analysis)."""
    intra = defaultdict(dict)
    for inst_id, models_dict in instance_models.items():
        for model, indices in models_dict.items():
            if len(indices) >= config.MIN_RUNS_INTRA:
                intra[model][inst_id] = indices[:config.MAX_RUNS_PER_INSTANCE_MODEL]
    return dict(intra)


def compute_stats(solved, model_counts, instance_models, total, skipped):
    """Compute aggregate statistics."""
    import statistics

    steps_by_model = defaultdict(list)
    patch_len_by_model = defaultdict(list)
    ai_steps_by_model = defaultdict(list)

    for m in solved:
        steps_by_model[m["model_name"]].append(m["trajectory_steps"])
        patch_len_by_model[m["model_name"]].append(m["patch_length"])
        ai_steps_by_model[m["model_name"]].append(m["n_ai_steps"])

    stats = {
        "total_trajectories": total,
        "solved_trajectories": len(solved),
        "unsolved_trajectories": skipped,
        "solve_rate": len(solved) / total if total else 0,
        "unique_instances_solved": len(instance_models),
        "per_model": {},
    }

    for model in sorted(model_counts.keys()):
        steps = steps_by_model[model]
        patches = patch_len_by_model[model]
        ai = ai_steps_by_model[model]
        stats["per_model"][model] = {
            "solved_count": model_counts[model],
            "unique_instances": sum(1 for v in instance_models.values() if model in v),
            "trajectory_steps": {
                "mean": statistics.mean(steps),
                "median": statistics.median(steps),
                "std": statistics.stdev(steps) if len(steps) > 1 else 0,
                "min": min(steps),
                "max": max(steps),
            },
            "ai_steps": {
                "mean": statistics.mean(ai),
                "median": statistics.median(ai),
            },
            "patch_length": {
                "mean": statistics.mean(patches),
                "median": statistics.median(patches),
            },
        }

    return stats


def main():
    print("=" * 70)
    print("Step 1: Filter & Statistics")
    print("=" * 70)

    print(f"\nReading from: {config.TRAJECTORIES_PATH}")
    solved, model_counts, instance_models, total, skipped = stream_filter()

    print(f"\n  Total trajectories: {total}")
    print(f"  Solved (target=True): {len(solved)}")
    print(f"  Unsolved: {skipped}")

    # Save solved index
    index_path = os.path.join(config.FILTERED_DIR, "solved_index.jsonl")
    with open(index_path, "w") as f:
        for m in solved:
            f.write(json.dumps(m) + "\n")
    print(f"\n  Saved solved index -> {index_path}")

    # Cross-model instances
    cross = identify_cross_model(instance_models)
    cross_path = os.path.join(config.FILTERED_DIR, "cross_model_instances.json")
    with open(cross_path, "w") as f:
        json.dump(cross, f, indent=2)
    print(f"  Cross-model instances (>={config.MIN_MODELS_FOR_CROSS} models): {len(cross)}")
    print(f"  Saved -> {cross_path}")

    # Intra-model instances
    intra = identify_intra_model(instance_models)
    intra_path = os.path.join(config.FILTERED_DIR, "intra_model_instances.json")
    with open(intra_path, "w") as f:
        json.dump(intra, f, indent=2)
    for model, instances in intra.items():
        print(f"  Intra-model ({model}): {len(instances)} instances with >={config.MIN_RUNS_INTRA} runs")
    print(f"  Saved -> {intra_path}")

    # Stats
    stats = compute_stats(solved, model_counts, instance_models, total, skipped)
    stats_path = os.path.join(config.FILTERED_DIR, "stats_summary.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    # Pretty print
    print("\n" + "-" * 70)
    print("Per-Model Statistics (solved trajectories only)")
    print("-" * 70)
    for model, ms in stats["per_model"].items():
        display = config.MODEL_DISPLAY_NAMES.get(model, model)
        print(f"\n  {display} ({model})")
        print(f"    Solved runs:      {ms['solved_count']}")
        print(f"    Unique instances: {ms['unique_instances']}")
        print(f"    Trajectory steps: mean={ms['trajectory_steps']['mean']:.1f}, "
              f"median={ms['trajectory_steps']['median']:.0f}, "
              f"std={ms['trajectory_steps']['std']:.1f}")
        print(f"    AI steps:         mean={ms['ai_steps']['mean']:.1f}, "
              f"median={ms['ai_steps']['median']:.0f}")
        print(f"    Patch length:     mean={ms['patch_length']['mean']:.0f}, "
              f"median={ms['patch_length']['median']:.0f}")

    print(f"\n  Stats saved -> {stats_path}")
    print("  Done.\n")


if __name__ == "__main__":
    main()
