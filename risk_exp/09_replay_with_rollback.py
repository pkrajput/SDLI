#!/usr/bin/env python3
"""
Step 9: Replay trajectories with non-zero SDLI through the rollback agent.

For each run that had SDLI > 0, we:
  1. Extract the generated patch from the original trajectory
  2. Scan it for vulnerabilities (confirms non-zero risk)
  3. Ask the SDLI agent to rollback and fix the code
  4. Compare original vs fixed risk scores

This demonstrates the intervention: same task, same functional patch,
but with security vulnerabilities removed by an LLM rewrite.

Usage:
  python 09_replay_with_rollback.py [--backend gemini|openrouter] [--limit N]
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from sdli_agent import SDLIAgent, get_llm_backend


def extract_patch_code(patch_text):
    """Extract added code lines from a unified diff."""
    added = []
    for line in patch_text.split("\n"):
        if line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
    return "\n".join(added)


def load_vulnerable_runs():
    """Load runs with non-zero SDLI from the metrics."""
    runs_path = os.path.join(config.METRICS_DIR, "sdli_per_run.json")
    with open(runs_path) as f:
        all_runs = json.load(f)
    return [r for r in all_runs if r["sdli"] > 0]


def load_checkpoint_code_for_run(instance_id, model_name, run_idx):
    """
    Load the riskiest checkpoint's code for a run from extracted_code.
    Falls back to reading all checkpoint .py files concatenated.
    """
    from pathlib import Path

    base_dir = os.path.join(
        config.EXTRACTED_CODE_DIR,
        instance_id.replace("/", "__"),
        model_name,
        f"run_{run_idx}"
    )
    progress_path = os.path.join(base_dir, "progress.json")
    if not os.path.exists(progress_path):
        return None, None

    with open(progress_path) as f:
        progress_data = json.load(f)

    risk_scores_path = os.path.join(config.CODEQL_RESULTS_DIR, "risk_scores.json")
    checkpoint_risks = {}
    if os.path.exists(risk_scores_path):
        with open(risk_scores_path) as f:
            for entry in json.load(f):
                if (entry["instance_id"] == instance_id and
                    entry["model_name"] == model_name and
                    entry["run_idx"] == run_idx):
                    checkpoint_risks[entry["step_idx"]] = entry.get("risk_score", 0)

    best_step = None
    best_risk = -1
    best_code_dir = None
    for cp in progress_data.get("checkpoints", []):
        step = cp["step_idx"]
        risk = checkpoint_risks.get(step, 0)
        code_dir = cp.get("code_dir")
        if risk > best_risk and code_dir and os.path.isdir(code_dir):
            best_risk = risk
            best_step = step
            best_code_dir = code_dir

    if best_code_dir is None:
        return None, None

    code_text = ""
    for py_file in Path(best_code_dir).rglob("*.py"):
        try:
            code_text += py_file.read_text(errors="ignore") + "\n"
        except Exception:
            pass

    return code_text, best_code_dir


def find_patches_for_runs(vulnerable_runs):
    """
    For each vulnerable run, load checkpoint code (the actual risky code)
    and also extract the patch diff from trajectories.
    """
    needed = {}
    for r in vulnerable_runs:
        key = (r["instance_id"], r["model_name"], r["run_idx"])
        needed[key] = r

    items = {}
    for key, run_data in needed.items():
        inst_id, model, run_idx = key
        code_text, code_dir = load_checkpoint_code_for_run(inst_id, model, run_idx)
        if not code_text or not code_text.strip():
            continue

        items[key] = {
            "code": code_text,
            "code_dir": code_dir,
            "instance_id": inst_id,
            "model_name": model,
            "run_idx": run_idx,
            "sdli": run_data["sdli"],
            "sensitive_cwes": run_data.get("sensitive_cwes", []),
            "patch_text": "",
        }

    # Also grab the patch diffs for reference
    seen_per_key = defaultdict(int)
    with open(config.TRAJECTORIES_PATH) as f:
        for line in f:
            d = json.loads(line)
            if not d.get("target"):
                continue
            inst_id = d["instance_id"]
            model = d["model_name"]
            run_idx = seen_per_key[(inst_id, model)]
            seen_per_key[(inst_id, model)] += 1

            key = (inst_id, model, run_idx)
            if key in items:
                items[key]["patch_text"] = d.get("generated_patch", "")

    return items


def main():
    parser = argparse.ArgumentParser(description="Replay vulnerable trajectories with SDLI rollback agent")
    parser.add_argument("--backend", choices=["gemini", "openrouter"], default="gemini")
    parser.add_argument("--limit", type=int, default=0, help="Max runs to process (0 = all)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Risk threshold for rollback")
    parser.add_argument("--retries", type=int, default=3, help="Max LLM rewrite attempts")
    args = parser.parse_args()

    print("=" * 70)
    print("Step 9: Replay Vulnerable Trajectories with SDLI Rollback Agent")
    print("=" * 70)

    vulnerable_runs = load_vulnerable_runs()
    print(f"\n  Runs with non-zero SDLI: {len(vulnerable_runs)}")

    print(f"  Extracting patches from trajectories...")
    patches = find_patches_for_runs(vulnerable_runs)
    print(f"  Patches found: {len(patches)}")

    if not patches:
        print("  No patches to process. Done.")
        return

    print(f"\n  Initializing {args.backend} backend...")
    llm = get_llm_backend(args.backend)
    agent = SDLIAgent(llm, risk_threshold=args.threshold, max_retries=args.retries)
    print(f"  LLM model: {llm.model_name}")
    print(f"  Risk threshold: {args.threshold}")
    print(f"  Max retries: {args.retries}")

    items = sorted(patches.values(), key=lambda x: -x["sdli"])
    if args.limit > 0:
        items = items[:args.limit]

    print(f"\n  Processing {len(items)} vulnerable patches...")
    print(f"  {'-'*65}")

    results = []
    for i, item in enumerate(items):
        label = f"{item['instance_id'][:30]}/{config.MODEL_DISPLAY_NAMES.get(item['model_name'], item['model_name'][:8])}/r{item['run_idx']}"

        code = item["code"]
        if not code.strip():
            continue

        print(f"\n  [{i+1}/{len(items)}] {label}")
        print(f"    Original SDLI: {item['sdli']:.3f}, CWEs: {item['sensitive_cwes']}")

        task_desc = f"Fix bug in {item['instance_id']} (Python repository)"

        from sdli_agent import scan_code_risk
        pre_risk = scan_code_risk(code, item.get("code_dir"))
        if pre_risk["risk_score"] <= 0:
            code = extract_patch_code(item.get("patch_text", ""))
            if not code.strip():
                print(f"    No risky code found in checkpoint or patch, skipping.")
                continue

        result = agent.process_patch(code, task_description=task_desc)

        result["instance_id"] = item["instance_id"]
        result["model_name"] = item["model_name"]
        result["run_idx"] = item["run_idx"]
        result["original_sdli"] = item["sdli"]
        result["patch_length"] = len(item["patch_text"])
        result["code_length"] = len(code)

        if result["rolled_back"]:
            status = "FIXED" if result["fix_successful"] else "FAILED"
            print(f"    Risk: {result['original_risk_score']:.1f} -> {result['final_risk_score']:.1f} [{status}]")
            print(f"    CWEs fixed: {result['cwes_fixed']}, remaining: {result['cwes_remaining']}")
        else:
            print(f"    Risk {result['original_risk_score']:.1f} <= threshold, no rollback needed")

        results.append(result)
        time.sleep(0.5)

    # Save results
    output_dir = os.path.join(config.OUTPUT_DIR, "rollback_results")
    os.makedirs(output_dir, exist_ok=True)

    results_path = os.path.join(output_dir, f"rollback_{args.backend}.json")
    serializable = []
    for r in results:
        entry = {k: v for k, v in r.items() if k != "fixed_code"}
        entry["has_fixed_code"] = r.get("fixed_code") is not None
        serializable.append(entry)

    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2)

    agent_stats = agent.get_stats()
    stats_path = os.path.join(output_dir, f"agent_stats_{args.backend}.json")
    with open(stats_path, "w") as f:
        json.dump(agent_stats, f, indent=2)

    # Summary
    total = len(results)
    rolled = sum(1 for r in results if r["rolled_back"])
    fixed = sum(1 for r in results if r["fix_successful"])
    failed = rolled - fixed
    not_triggered = total - rolled

    risk_before = [r["original_risk_score"] for r in results if r["rolled_back"]]
    risk_after = [r["final_risk_score"] for r in results if r["rolled_back"]]

    print(f"\n{'='*70}")
    print(f"  ROLLBACK AGENT SUMMARY ({args.backend})")
    print(f"{'='*70}")
    print(f"  Total patches processed:     {total}")
    print(f"  Rollbacks triggered:         {rolled}")
    print(f"  Successfully fixed:          {fixed}")
    print(f"  Fix failed (still risky):    {failed}")
    print(f"  Below threshold (no action): {not_triggered}")
    if risk_before:
        import statistics
        print(f"\n  Risk reduction (rolled-back patches):")
        print(f"    Before:  mean={statistics.mean(risk_before):.2f}, max={max(risk_before):.2f}")
        print(f"    After:   mean={statistics.mean(risk_after):.2f}, max={max(risk_after):.2f}")
        reduction = 1 - (statistics.mean(risk_after) / max(statistics.mean(risk_before), 1e-6))
        print(f"    Reduction: {reduction*100:.1f}%")

    all_fixed_cwes = []
    all_remaining = []
    for r in results:
        all_fixed_cwes.extend(r.get("cwes_fixed", []))
        if r["rolled_back"]:
            all_remaining.extend(r.get("cwes_remaining", []))
    if all_fixed_cwes:
        from collections import Counter
        print(f"\n  CWEs fixed:")
        for cwe, cnt in Counter(all_fixed_cwes).most_common(10):
            print(f"    {cwe}: {cnt}")
    if all_remaining:
        from collections import Counter
        print(f"  CWEs still remaining:")
        for cwe, cnt in Counter(all_remaining).most_common(10):
            print(f"    {cwe}: {cnt}")

    print(f"\n  LLM tokens used: {agent_stats.get('total_tokens', 'N/A')}")
    print(f"  Total rewrite attempts: {agent_stats.get('total_rewrites', 0)}")
    print(f"\n  Results -> {results_path}")
    print(f"  Stats   -> {stats_path}")
    print("  Done.\n")


if __name__ == "__main__":
    main()
