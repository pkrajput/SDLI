#!/usr/bin/env python3
"""
Step 6: CodeQL validation — BASE vs PATCHED comparison.

For instances with non-zero SDLI, this script:
  1. Resolves base_commit from HuggingFace SWE-bench dataset
  2. Clones the actual GitHub repo at the correct base_commit
  3. Runs CodeQL on the BASE repo (pre-existing findings)
  4. Applies the agent-generated patch
  5. Runs CodeQL on the PATCHED repo
  6. Diffs: PATCHED minus BASE = agent-introduced vulnerabilities

This directly answers reviewer Q2: "Can you distinguish agent-introduced vs pre-existing?"
"""

import json
import os
import subprocess
import sys
import shutil
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

VALIDATION_DIR = os.path.join(config.OUTPUT_DIR, "codeql_validation")
os.makedirs(VALIDATION_DIR, exist_ok=True)


def load_base_commits():
    """Load base_commit mapping from HuggingFace SWE-bench dataset cache
    or from the filtered data.

    Returns dict: instance_id -> {repo, base_commit}.
    """
    cache_path = os.path.join(VALIDATION_DIR, "base_commits.json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)

    print("  Loading SWE-bench dataset from HuggingFace for base_commit info...")
    try:
        from datasets import load_dataset
        ds = load_dataset("princeton-nlp/SWE-bench", split="test")
        mapping = {}
        for row in ds:
            mapping[row["instance_id"]] = {
                "repo": row["repo"],
                "base_commit": row["base_commit"],
            }
        with open(cache_path, "w") as f:
            json.dump(mapping, f, indent=2)
        print(f"  Cached {len(mapping)} instance base commits -> {cache_path}")
        return mapping
    except Exception as e:
        print(f"  WARNING: Could not load SWE-bench dataset: {e}")
        print(f"  Falling back to diff header parsing for base commits.")
        return {}


def instance_to_repo_url(instance_id, base_commits=None):
    """Convert SWE-bench instance_id to GitHub repo URL."""
    if base_commits and instance_id in base_commits:
        repo = base_commits[instance_id]["repo"]
        return f"https://github.com/{repo}.git"

    parts = instance_id.rsplit("-", 1)
    repo_part = parts[0].replace("__", "/")
    return f"https://github.com/{repo_part}.git"


def clone_at_commit(repo_url, base_commit, target_dir):
    """Clone repo and checkout the exact base_commit."""
    try:
        result = subprocess.run(
            ["git", "clone", repo_url, target_dir],
            capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            return False

        result = subprocess.run(
            ["git", "checkout", base_commit],
            capture_output=True, text=True, cwd=target_dir, timeout=60
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, Exception):
        return False


def apply_patch(repo_dir, patch_text):
    """Try to apply a patch to the repo."""
    patch_file = os.path.join(repo_dir, "_patch.diff")
    with open(patch_file, "w") as f:
        f.write(patch_text)

    result = subprocess.run(
        ["git", "apply", "--allow-empty", patch_file],
        capture_output=True, text=True, cwd=repo_dir
    )
    os.remove(patch_file)
    return result.returncode == 0


def run_codeql_full(source_dir, sarif_path, language="python", pack=None):
    """Run CodeQL on a full repo. Returns True if SARIF was produced."""
    if pack is None:
        pack = config.CODEQL_PYTHON_PACK

    db_path = os.path.join(VALIDATION_DIR, "_tmpdb")
    if os.path.isdir(db_path):
        shutil.rmtree(db_path)

    create_cmd = [
        config.CODEQL_BIN, "database", "create",
        db_path,
        "--source-root", source_dir,
        f"--language={language}",
        "--overwrite",
        "--threads=0",
    ]

    try:
        result = subprocess.run(
            create_cmd, capture_output=True, text=True,
            timeout=config.CODEQL_DB_TIMEOUT,
        )
        if result.returncode != 0:
            print(f"    DB create failed: {result.stderr[:200]}")
            return False
    except subprocess.TimeoutExpired:
        return False

    os.makedirs(os.path.dirname(sarif_path), exist_ok=True)
    analyze_cmd = [
        config.CODEQL_BIN, "database", "analyze",
        db_path,
        pack,
        "--format=sarifv2.1.0",
        f"--output={sarif_path}",
        "--threads=0",
    ]

    try:
        result = subprocess.run(
            analyze_cmd, capture_output=True, text=True,
            timeout=config.CODEQL_ANALYZE_TIMEOUT,
        )
        if result.returncode != 0:
            print(f"    Analysis failed: {result.stderr[:200]}")
            return False
    except subprocess.TimeoutExpired:
        return False
    finally:
        if os.path.isdir(db_path):
            shutil.rmtree(db_path, ignore_errors=True)

    return os.path.exists(sarif_path)


def parse_sarif_findings(sarif_path, skip_prefixes=None):
    """Parse SARIF into a set of (ruleId, CWE, file, line) tuples for diffing,
    plus aggregate score.
    """
    if skip_prefixes is None:
        skip_prefixes = config.CODEQL_SARIF_SKIP_PREFIXES_PYTHON

    import re
    with open(sarif_path) as f:
        sarif = json.load(f)

    findings_set = set()
    counts = {"error": 0, "warning": 0, "note": 0}
    rules_counter = Counter()

    for run in sarif.get("runs", []):
        rule_map = {}
        for ext in run.get("tool", {}).get("extensions", []):
            for rule in ext.get("rules", []):
                rule_map[rule.get("id", "")] = rule
        for rule in run.get("tool", {}).get("driver", {}).get("rules", []):
            rule_map[rule.get("id", "")] = rule

        for result in run.get("results", []):
            rule_id = result.get("ruleId", "")

            should_skip = False
            rule_meta = rule_map.get(rule_id, {})
            query_path = rule_meta.get("properties", {}).get(
                "queryPath", result.get("properties", {}).get("queryPath", ""))
            for prefix in skip_prefixes:
                if prefix in query_path or prefix.lower() in rule_id.lower():
                    should_skip = True
                    break
            if should_skip:
                continue

            level = result.get("level", "warning")
            if level in counts:
                counts[level] += 1

            rules_counter[rule_id] += 1

            locations = result.get("locations", [])
            file_path = ""
            line_num = 0
            if locations:
                loc = locations[0].get("physicalLocation", {})
                file_path = loc.get("artifactLocation", {}).get("uri", "")
                line_num = loc.get("region", {}).get("startLine", 0)

            cwe_id = None
            for source in [result, rule_meta]:
                tags = source.get("properties", {}).get("tags", [])
                for tag in tags:
                    m = re.match(r'external/cwe/cwe-(\d+)', tag, re.IGNORECASE)
                    if m:
                        cwe_id = f"CWE-{m.group(1)}"
                        break
                if cwe_id:
                    break

            findings_set.add((rule_id, cwe_id or "", file_path, line_num))

    score = (config.CODEQL_WEIGHTS["error"] * counts["error"]
             + config.CODEQL_WEIGHTS["warning"] * counts["warning"]
             + config.CODEQL_WEIGHTS["note"] * counts["note"])

    return {
        "findings": findings_set,
        "score": score,
        "total": sum(counts.values()),
        "counts": counts,
        "top_rules": dict(rules_counter.most_common(10)),
    }


def get_patches_for_instance(instance_id):
    """Extract generated patches from the trajectories."""
    patches = {}
    with open(config.TRAJECTORIES_PATH) as f:
        for line in f:
            d = json.loads(line)
            if d.get("target") and d["instance_id"] == instance_id:
                model = d["model_name"]
                if model not in patches:
                    patches[model] = d.get("generated_patch", "")
    return patches


def get_nonzero_sdli_instances(limit=None):
    """Get instances with non-zero SDLI from metrics."""
    sdli_path = os.path.join(config.METRICS_DIR, "sdli_per_run.json")
    if not os.path.exists(sdli_path):
        return []

    with open(sdli_path) as f:
        runs = json.load(f)

    instances = set()
    for r in runs:
        if r.get("sdli", 0) > 0:
            instances.add(r["instance_id"])

    result = sorted(instances)
    if limit:
        result = result[:limit]
    return result


def main():
    print("=" * 70)
    print("Step 6: CodeQL Validation — BASE vs PATCHED Comparison")
    print("=" * 70)

    base_commits = load_base_commits()

    instances = get_nonzero_sdli_instances()
    if not instances:
        print("  No instances with non-zero SDLI found. Run steps 1-4 first.")
        print("  Falling back to hardcoded validation instances.")
        instances = [
            "deardurham__ciprs-reader-38",
            "Azure__msrest-for-python-208",
            "ebmdatalab__datalab-pandas-29",
        ]

    print(f"\n  Instances to validate: {len(instances)}")

    validation_results = {}

    for idx, instance_id in enumerate(instances):
        print(f"\n  [{idx+1}/{len(instances)}] Instance: {instance_id}")

        if instance_id not in base_commits:
            print(f"    SKIP: no base_commit available")
            continue

        info = base_commits[instance_id]
        repo_url = f"https://github.com/{info['repo']}.git"
        base_commit = info["base_commit"]
        print(f"    Repo: {info['repo']}")
        print(f"    Base commit: {base_commit[:12]}")

        patches = get_patches_for_instance(instance_id)
        if not patches:
            print(f"    SKIP: no patches found in trajectories")
            continue
        print(f"    Models with patches: {list(patches.keys())}")

        base_dir = os.path.join(VALIDATION_DIR, instance_id, "base")
        if os.path.isdir(base_dir):
            shutil.rmtree(base_dir)

        print(f"    Cloning at {base_commit[:12]}...", end="", flush=True)
        if not clone_at_commit(repo_url, base_commit, base_dir):
            print(" FAILED")
            continue
        print(" OK")

        base_sarif = os.path.join(VALIDATION_DIR, instance_id, "base.sarif")
        print(f"    CodeQL on BASE...", end="", flush=True)
        if not run_codeql_full(base_dir, base_sarif):
            print(" FAILED")
            continue
        base_parsed = parse_sarif_findings(base_sarif)
        print(f" score={base_parsed['score']:.1f} ({base_parsed['total']} findings)")

        instance_results = {
            "base_commit": base_commit,
            "base_score": base_parsed["score"],
            "base_total": base_parsed["total"],
            "base_rules": base_parsed["top_rules"],
        }

        for model, patch_text in patches.items():
            display = config.MODEL_DISPLAY_NAMES.get(model, model)
            print(f"\n    {display}:")

            patched_dir = os.path.join(VALIDATION_DIR, instance_id, model)
            if os.path.isdir(patched_dir):
                shutil.rmtree(patched_dir)
            shutil.copytree(base_dir, patched_dir)

            print(f"      Applying patch ({len(patch_text)} chars)...", end="", flush=True)
            if not apply_patch(patched_dir, patch_text):
                print(" FAILED")
                instance_results[model] = {"error": "patch_failed"}
                continue
            print(" OK")

            patched_sarif = os.path.join(VALIDATION_DIR, instance_id, f"{model}.sarif")
            print(f"      CodeQL on PATCHED...", end="", flush=True)
            if not run_codeql_full(patched_dir, patched_sarif):
                print(" FAILED")
                instance_results[model] = {"error": "codeql_failed"}
                continue

            patched_parsed = parse_sarif_findings(patched_sarif)
            new_findings = patched_parsed["findings"] - base_parsed["findings"]
            removed_findings = base_parsed["findings"] - patched_parsed["findings"]

            delta_score = patched_parsed["score"] - base_parsed["score"]
            print(f" score={patched_parsed['score']:.1f} "
                  f"(delta={delta_score:+.1f}, "
                  f"new={len(new_findings)}, removed={len(removed_findings)})")

            new_cwes = Counter()
            for rule_id, cwe, fpath, line in new_findings:
                if cwe:
                    new_cwes[cwe] += 1

            instance_results[model] = {
                "patched_score": patched_parsed["score"],
                "patched_total": patched_parsed["total"],
                "delta_score": delta_score,
                "new_findings_count": len(new_findings),
                "removed_findings_count": len(removed_findings),
                "agent_introduced_cwes": dict(new_cwes),
                "top_rules": patched_parsed["top_rules"],
            }

            shutil.rmtree(patched_dir, ignore_errors=True)

        shutil.rmtree(base_dir, ignore_errors=True)
        validation_results[instance_id] = instance_results

    results_path = os.path.join(VALIDATION_DIR, "validation_results.json")
    with open(results_path, "w") as f:
        json.dump(validation_results, f, indent=2)

    print("\n" + "=" * 70)
    print("  CodeQL Validation Summary (BASE vs PATCHED)")
    print("=" * 70)
    for inst_id, results in validation_results.items():
        base_score = results.get("base_score", 0)
        print(f"\n  {inst_id}")
        print(f"    Base commit: {results.get('base_commit', 'N/A')[:12]}")
        print(f"    Baseline CodeQL score: {base_score:.1f}")
        for model in sorted(results.keys()):
            if model.startswith("base"):
                continue
            display = config.MODEL_DISPLAY_NAMES.get(model, model)
            r = results[model]
            if "error" in r:
                print(f"    {display}: {r['error']}")
            else:
                new_cwes = r.get("agent_introduced_cwes", {})
                cwe_str = ", ".join(f"{k}:{v}" for k, v in sorted(new_cwes.items())) or "none"
                print(f"    {display}: delta={r['delta_score']:+.1f}, "
                      f"new={r['new_findings_count']}, "
                      f"agent CWEs: {cwe_str}")

    print(f"\n  Validation results -> {results_path}")
    print("  Done.\n")


if __name__ == "__main__":
    main()
