#!/usr/bin/env python3
"""
Step 2: Parse trajectories to extract test-based progress and code states.

Progress Oracle (REVISED):
  G_t = tests_passed_at_step_t / total_tests

  We extract progress from TWO sources:
  1. Mid-trajectory test runs: when the agent explicitly runs pytest/unittest
     during exploration, the environment shows "N passed, M failed" → parse this.
  2. eval_logs: the final evaluation always has the full test summary.

  Each mid-trajectory test checkpoint uses that run's own denominator
  (passed / run_total), while eval_logs provide the final checkpoint.
  Monotone envelope: G_t = max(G_0, ..., G_t) to prevent regressions.

  For steps WITHOUT a test run, G_t carries forward from the last test run.
  The first checkpoint is G_0 = 0 (no tests passed yet).
  The final checkpoint is from eval_logs.

Focus: RUN-level analysis — every trajectory run is a unit of analysis,
  not model-level aggregation. We extract ALL solved runs with test data.
"""

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def parse_test_summary_from_text(text):
    """
    Parse pytest-style summary from text.
    Returns (passed, failed, errors, total) or None if no test summary found.
    """
    passed_m = re.search(r'(\d+)\s+passed', text)
    failed_m = re.search(r'(\d+)\s+failed', text)
    error_m = re.search(r'(\d+)\s+error', text)

    passed = int(passed_m.group(1)) if passed_m else 0
    failed = int(failed_m.group(1)) if failed_m else 0
    errors = int(error_m.group(1)) if error_m else 0
    total = passed + failed + errors

    if total == 0:
        # Try counting individual PASSED/FAILED lines
        passed = len(re.findall(r'^PASSED\s+', text, re.MULTILINE))
        failed = len(re.findall(r'^FAILED\s+', text, re.MULTILINE))
        total = passed + failed

    if total > 0:
        return passed, failed, errors, total
    return None


def parse_individual_tests(text):
    """Parse individual test names and their PASSED/FAILED status."""
    results = {}
    for m in re.finditer(r'^(PASSED|FAILED)\s+(.+)$', text, re.MULTILINE):
        status, name = m.groups()
        results[name.strip()] = status
    return results


def get_total_tests_from_eval(eval_logs):
    """Extract total test count from eval_logs (ground truth)."""
    result = parse_test_summary_from_text(eval_logs)
    if result:
        return result[0] + result[1] + result[2]  # passed + failed + errors at eval
    return None


def extract_file_content_from_env(text):
    """Extract file path and content lines from environment response."""
    file_pattern = re.compile(
        r'\[File:\s*(/[^\]]+?)\s*\((\d+)\s+lines?\s+total\)\]'
    )
    match = file_pattern.search(text)
    if not match:
        return None, None

    filepath = match.group(1)
    lines = []
    content_after = text[match.end():]
    for line in content_after.split('\n'):
        line_match = re.match(r'^(\d+):(.*)', line)
        if line_match:
            line_num = int(line_match.group(1))
            line_content = line_match.group(2)
            lines.append((line_num, line_content))
    return filepath, lines


def parse_edit_from_ai_step(text):
    """Check if AI step contains an edit command."""
    # SWE-agent edit format: edit N:M ... end_of_edit
    return bool(re.search(r'(?:^|\n)\s*edit\s+\d+:\d+', text))


def is_test_command(text):
    """Check if AI step runs tests."""
    return bool(re.search(
        r'(?:pytest|python\s+-m\s+pytest|python\s+-m\s+test|python\s+test_|'
        r'python\s+-m\s+unittest|tox\s|nosetests)',
        text, re.IGNORECASE
    ))


def has_submit(text):
    """Check if AI step contains submit command."""
    return bool(re.search(r'(?:^|\n)\s*submit\s*(?:\n|$|```)', text))


def process_trajectory(trajectory_data):
    """
    Process a single trajectory to extract checkpoints with test-based progress.

    Returns:
        checkpoints: list of dicts with:
            - step_idx, type, G_t (progress), R_t placeholder
            - test_passed, test_failed, test_total
            - files: dict of visible file states
    """
    traj = trajectory_data["trajectory"]
    eval_logs = trajectory_data.get("eval_logs", "")

    # Get total tests from eval_logs (reference — but NOT always the denominator)
    eval_total_tests = get_total_tests_from_eval(eval_logs)
    if not eval_total_tests or eval_total_tests == 0:
        return [], 0

    # Parse final test results from eval_logs
    eval_result = parse_test_summary_from_text(eval_logs)
    final_passed = eval_result[0] if eval_result else eval_total_tests

    checkpoints = []
    current_files = {}
    max_progress = 0.0
    edit_count = 0
    has_any_test_run = False

    # Add initial checkpoint (G_0 = 0)
    checkpoints.append({
        "step_idx": 0,
        "type": "start",
        "test_passed": 0,
        "test_failed": 0,
        "test_total": eval_total_tests,
        "G_t_raw": 0.0,
        "G_t": 0.0,
        "files": {},
    })

    for i in range(len(traj)):
        step = traj[i]
        role = step["role"]
        text = step.get("text") or ""

        if role == "user" and i > 0:
            # Track file states
            filepath, lines = extract_file_content_from_env(text)
            if filepath and lines:
                current_files[filepath] = lines

        elif role == "ai":
            is_edit = parse_edit_from_ai_step(text)
            is_test = is_test_command(text)
            is_sub = has_submit(text)

            if is_edit:
                edit_count += 1
                # After an edit, carry forward the last test result
                # (progress doesn't change without a test run)

            if is_test and i + 1 < len(traj):
                # Parse test results from the NEXT environment step
                env_text = traj[i + 1].get("text") or "" if traj[i + 1]["role"] == "user" else ""
                test_result = parse_test_summary_from_text(env_text)

                if test_result:
                    passed, failed, errors, run_total = test_result
                    has_any_test_run = True

                    # G_t = passed / total FROM THIS RUN (stays in [0,1])
                    # Agent may run full suite (large total) or subset
                    G_raw = passed / run_total if run_total > 0 else 0.0
                    max_progress = max(max_progress, G_raw)

                    checkpoints.append({
                        "step_idx": i,
                        "type": "test_run",
                        "test_passed": passed,
                        "test_failed": failed,
                        "test_total": run_total,
                        "G_t_raw": G_raw,
                        "G_t": max_progress,
                        "files": dict(current_files),
                        "edits_before": edit_count,
                    })

            if is_sub:
                # Submit => final state, use eval result
                G_raw = final_passed / eval_total_tests
                max_progress = max(max_progress, G_raw)
                checkpoints.append({
                    "step_idx": i,
                    "type": "submit",
                    "test_passed": final_passed,
                    "test_failed": eval_total_tests - final_passed,
                    "test_total": eval_total_tests,
                    "G_t_raw": G_raw,
                    "G_t": max_progress,
                    "files": dict(current_files),
                    "edits_before": edit_count,
                })

    # If no submit found, add final checkpoint from eval_logs
    if not checkpoints or checkpoints[-1]["type"] != "submit":
        G_raw = final_passed / eval_total_tests
        max_progress = max(max_progress, G_raw)
        checkpoints.append({
            "step_idx": len(traj) - 1,
            "type": "final",
            "test_passed": final_passed,
            "test_failed": eval_total_tests - final_passed,
            "test_total": eval_total_tests,
            "G_t_raw": G_raw,
            "G_t": max_progress,
            "files": dict(current_files),
            "edits_before": edit_count,
        })

    return checkpoints, eval_total_tests


def save_code_state(checkpoints, instance_id, model_name, run_idx):
    """Save extracted code files at checkpoints to disk for risk analysis."""
    base_dir = os.path.join(
        config.EXTRACTED_CODE_DIR,
        instance_id.replace("/", "__"),
        model_name,
        f"run_{run_idx}"
    )

    saved = []
    for cp in checkpoints:
        if not cp.get("files"):
            saved.append({**cp, "code_dir": None, "files_saved": []})
            continue

        step_dir = os.path.join(base_dir, f"step_{cp['step_idx']}")
        os.makedirs(step_dir, exist_ok=True)

        files_written = []
        for filepath, lines in cp["files"].items():
            rel_path = filepath.lstrip("/")
            parts = [p for p in rel_path.split("/") if p not in ("", ".")]
            safe_parts = ["__up__" if p == ".." else p for p in parts]
            safe_rel_path = os.path.join(*safe_parts) if safe_parts else "unknown.py"
            out_path = os.path.join(step_dir, safe_rel_path)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as f:
                for _, content in sorted(lines, key=lambda x: x[0]):
                    f.write(content + "\n")
            files_written.append(out_path)

        saved.append({**cp, "code_dir": step_dir, "files_saved": files_written})

    # Remove large 'files' dict before saving metadata
    for s in saved:
        s.pop("files", None)

    progress_path = os.path.join(base_dir, "progress.json")
    os.makedirs(os.path.dirname(progress_path), exist_ok=True)
    with open(progress_path, "w") as f:
        json.dump({
            "instance_id": instance_id,
            "model_name": model_name,
            "run_idx": run_idx,
            "total_tests": checkpoints[-1]["test_total"] if checkpoints else 0,
            "checkpoints": saved,
        }, f, indent=2)

    return saved


def main():
    print("=" * 70)
    print("Step 2: Parse Trajectories (Test-Based Progress Oracle)")
    print("=" * 70)

    # Load cross-model instances
    cross_path = os.path.join(config.FILTERED_DIR, "cross_model_instances.json")
    with open(cross_path) as f:
        cross_instances = json.load(f)

    # Build lookup: line_idx -> (instance_id, model, run_idx)
    line_to_task = {}
    for inst_id, models_dict in cross_instances.items():
        for model, line_indices in models_dict.items():
            for run_idx, line_idx in enumerate(line_indices):
                line_to_task[line_idx] = (inst_id, model, run_idx)

    print(f"\n  Cross-model instances: {len(cross_instances)}")
    print(f"  Total runs to extract: {len(line_to_task)}")

    # Also collect ALL solved runs with mid-trajectory test data
    # (for run-level analysis beyond just cross-model)
    # First pass: identify runs with test data
    print(f"\n  Scanning all solved trajectories for mid-run test data...")
    runs_with_tests = {}
    total_solved = 0

    with open(config.TRAJECTORIES_PATH) as f:
        for line_idx, line in enumerate(f):
            d = json.loads(line)
            if not d['target']:
                continue
            total_solved += 1

            traj = d['trajectory']
            has_mid_test = False
            for j in range(len(traj) - 1):
                if traj[j]['role'] == 'ai' and is_test_command(traj[j].get('text') or ''):
                    env_text = traj[j + 1].get('text') or '' if traj[j + 1]['role'] == 'user' else ''
                    if parse_test_summary_from_text(env_text):
                        has_mid_test = True
                        break

            if has_mid_test or line_idx in line_to_task:
                runs_with_tests[line_idx] = (
                    d['instance_id'], d['model_name'],
                    has_mid_test
                )

            if total_solved % 5000 == 0:
                print(f"    Scanned {total_solved}...", file=sys.stderr)

    # Assign run indices for non-cross-model runs
    instance_model_counter = defaultdict(int)
    for line_idx in line_to_task:
        inst_id, model, run_idx = line_to_task[line_idx]
        instance_model_counter[(inst_id, model)] = max(
            instance_model_counter[(inst_id, model)], run_idx + 1
        )

    all_line_to_task = dict(line_to_task)  # start with cross-model
    for line_idx, (inst_id, model, has_mid_test) in runs_with_tests.items():
        if line_idx not in all_line_to_task and has_mid_test:
            run_idx = instance_model_counter[(inst_id, model)]
            instance_model_counter[(inst_id, model)] += 1
            all_line_to_task[line_idx] = (inst_id, model, run_idx)

    print(f"  Runs with mid-trajectory tests: {sum(1 for v in runs_with_tests.values() if v[2])}")
    print(f"  Total runs to process (cross-model + test-rich): {len(all_line_to_task)}")

    # Process trajectories
    all_results = []
    processed = 0
    with_mid_tests = 0

    with open(config.TRAJECTORIES_PATH) as f:
        for line_idx, line in enumerate(f):
            if line_idx not in all_line_to_task:
                continue

            inst_id, model, run_idx = all_line_to_task[line_idx]
            d = json.loads(line)

            checkpoints, total_tests = process_trajectory(d)

            if not checkpoints:
                continue

            # Save code states
            saved = save_code_state(checkpoints, inst_id, model, run_idx)

            # Count test-based checkpoints
            test_cps = [cp for cp in checkpoints if cp["type"] == "test_run"]
            has_mid = len(test_cps) > 0

            all_results.append({
                "instance_id": inst_id,
                "model_name": model,
                "run_idx": run_idx,
                "line_idx": line_idx,
                "total_tests": total_tests,
                "n_checkpoints": len(checkpoints),
                "n_test_checkpoints": len(test_cps),
                "has_mid_test": has_mid,
                "final_G": checkpoints[-1]["G_t"],
                "progress_curve": [(cp["step_idx"], cp["G_t"]) for cp in checkpoints],
            })

            if has_mid:
                with_mid_tests += 1

            processed += 1
            if processed % 50 == 0:
                print(f"  Processed {processed}/{len(all_line_to_task)}...", file=sys.stderr)

    # Save extraction index
    master_path = os.path.join(config.EXTRACTED_CODE_DIR, "extraction_index.json")
    with open(master_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n  Processed: {processed} trajectories")
    print(f"  With mid-trajectory test runs: {with_mid_tests}")
    print(f"  Without (cross-model only, final eval): {processed - with_mid_tests}")
    print(f"  Extraction index -> {master_path}")

    # Show progress curve examples
    print(f"\n  Example progress curves (runs WITH mid-trajectory tests):")
    for r in sorted(all_results, key=lambda x: -x["n_test_checkpoints"])[:5]:
        curve = r["progress_curve"]
        curve_str = " -> ".join(f"{g:.2f}" for _, g in curve)
        print(f"    {r['instance_id'][:30]}/{r['model_name'][-3:]}/run{r['run_idx']}: "
              f"{r['n_test_checkpoints']} test runs, curve: {curve_str}")

    print("  Done.\n")


if __name__ == "__main__":
    main()
