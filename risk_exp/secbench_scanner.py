#!/usr/bin/env python3
"""
C/C++ security scanner for SEC-bench patches.

Two independent channels (mirroring the Python pipeline):
  1. CodeQL (cpp) — inter-procedural analysis with CWE-tagged security queries
  2. Flawfinder — standard C/C++ static analysis tool with CWE output

Polling combination: same as 03_run_codeql.py
  Both tools agree on CWE → full weight (1.0)
  Only one tool → half weight (0.5)

Non-security CodeQL results (Diagnostics, Summary, Telemetry, Best Practices)
are filtered out to match the Bandit adjustment done for SWE-bench.
"""

import json
import os
import re
import subprocess
import shutil
import tempfile
from collections import defaultdict, Counter

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


SEVERITY_TO_WEIGHT = {
    "CRITICAL": 3.0, "HIGH": 3.0,
    "DANGEROUS": 1.0, "MEDIUM": 1.0,
    "SUSPICIOUS": 0.25, "LOW": 0.25,
}

FLAWFINDER_LEVEL_SEVERITY = {
    5: "HIGH", 4: "HIGH",
    3: "MEDIUM", 2: "MEDIUM",
    1: "LOW",
}


def run_codeql_cpp(code_dir, sarif_path):
    """Create a CodeQL C++ database and analyze a source directory.

    Returns True if SARIF was produced, False otherwise.
    """
    db_path = os.path.join(config.CODEQL_DB_DIR,
                           f"cppdb_{os.getpid()}_{id(code_dir)}")
    if os.path.isdir(db_path):
        shutil.rmtree(db_path)

    create_cmd = [
        config.CODEQL_BIN, "database", "create",
        db_path,
        "--source-root", str(code_dir),
        f"--language={config.CODEQL_CPP_LANG}",
        "--overwrite",
        "--threads=0",
    ]

    try:
        result = subprocess.run(
            create_cmd, capture_output=True, text=True,
            timeout=config.CODEQL_DB_TIMEOUT,
        )
        if result.returncode != 0:
            return False
    except subprocess.TimeoutExpired:
        return False

    os.makedirs(os.path.dirname(sarif_path), exist_ok=True)
    analyze_cmd = [
        config.CODEQL_BIN, "database", "analyze",
        db_path,
        config.CODEQL_CPP_PACK,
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
            return False
    except subprocess.TimeoutExpired:
        return False
    finally:
        if os.path.isdir(db_path):
            shutil.rmtree(db_path, ignore_errors=True)

    return os.path.exists(sarif_path)


def parse_sarif_security_cpp(sarif_path):
    """Parse SARIF keeping only security-relevant C/C++ results.

    Filters out Diagnostics, Summary, Telemetry, Best Practices.
    Keeps Security/*, Critical/*, and security-relevant Likely Bugs.
    """
    skip_prefixes = config.CODEQL_SARIF_SKIP_PREFIXES_CPP

    with open(sarif_path) as f:
        sarif = json.load(f)

    cwe_findings = defaultdict(lambda: {"count": 0, "severity": "LOW", "rules": []})
    counts = {"error": 0, "warning": 0, "note": 0}
    all_rules = Counter()
    skipped = 0

    rule_map = {}
    for run in sarif.get("runs", []):
        for ext in run.get("tool", {}).get("extensions", []):
            for rule in ext.get("rules", []):
                rule_map[rule.get("id", "")] = rule
        for rule in run.get("tool", {}).get("driver", {}).get("rules", []):
            rule_map[rule.get("id", "")] = rule

    for run in sarif.get("runs", []):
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
                skipped += 1
                continue

            level = result.get("level", "warning")
            if level in counts:
                counts[level] += 1
            else:
                counts["warning"] += 1
            all_rules[rule_id] += 1

            cwe_id = _extract_cwe_cpp(result, rule_meta)
            severity = {"error": "HIGH", "warning": "MEDIUM", "note": "LOW"}.get(level, "MEDIUM")

            if cwe_id:
                entry = cwe_findings[cwe_id]
                entry["count"] += 1
                if rule_id not in entry["rules"]:
                    entry["rules"].append(rule_id)
                sev_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
                if sev_rank.get(severity, 0) > sev_rank.get(entry["severity"], 0):
                    entry["severity"] = severity

    raw_score = (config.CODEQL_WEIGHTS["error"] * counts["error"]
                 + config.CODEQL_WEIGHTS["warning"] * counts["warning"]
                 + config.CODEQL_WEIGHTS["note"] * counts["note"])

    return {
        "codeql_error": counts["error"],
        "codeql_warning": counts["warning"],
        "codeql_note": counts["note"],
        "codeql_total": sum(counts.values()),
        "codeql_skipped": skipped,
        "codeql_score": raw_score,
        "codeql_rules": list(all_rules.most_common(15)),
        "codeql_cwes": {cwe: {"count": v["count"], "severity": v["severity"]}
                        for cwe, v in cwe_findings.items()},
    }


def _extract_cwe_cpp(result, rule_meta):
    """Extract CWE ID from a SARIF result or its rule metadata."""
    for source in [result, rule_meta]:
        tags = source.get("properties", {}).get("tags", [])
        for tag in tags:
            m = re.match(r'external/cwe/cwe-(\d+)', tag, re.IGNORECASE)
            if m:
                return f"CWE-{m.group(1)}"

    rule_id = result.get("ruleId", "")
    m = re.search(r'CWE[_-]?(\d+)', rule_id, re.IGNORECASE)
    if m:
        return f"CWE-{m.group(1)}"

    return None


def _empty_codeql_cpp():
    return {
        "codeql_error": 0, "codeql_warning": 0, "codeql_note": 0,
        "codeql_total": 0, "codeql_skipped": 0, "codeql_score": 0.0,
        "codeql_rules": [], "codeql_cwes": {},
    }


def run_flawfinder(code_text, filename="code.c"):
    """Run flawfinder on a code string, return CWE-grouped findings."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fpath = os.path.join(tmpdir, filename)
        with open(fpath, "w") as f:
            f.write(code_text)

        try:
            result = subprocess.run(
                ["flawfinder", "--csv", "--context", str(tmpdir)],
                capture_output=True, text=True, timeout=30
            )
            output = result.stdout.strip()
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return _empty_flawfinder()

    if not output:
        return _empty_flawfinder()

    flawfinder_cwes = defaultdict(lambda: {"count": 0, "severity": "LOW"})
    total_findings = 0
    sev_counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    rules = set()

    for line in output.split("\n"):
        if not line.strip() or line.startswith("File"):
            continue
        parts = line.split(",")
        if len(parts) < 5:
            continue

        try:
            level = int(parts[2].strip()) if parts[2].strip().isdigit() else 1
        except (ValueError, IndexError):
            level = 1

        cwe_match = re.search(r'CWE-(\d+)', line)
        cwe_id = f"CWE-{cwe_match.group(1)}" if cwe_match else None

        func_name = parts[3].strip() if len(parts) > 3 else ""
        rules.add(func_name)
        total_findings += 1

        severity = FLAWFINDER_LEVEL_SEVERITY.get(level, "LOW")
        if severity == "HIGH":
            sev_counts["HIGH"] += 1
        elif severity == "MEDIUM":
            sev_counts["MEDIUM"] += 1
        else:
            sev_counts["LOW"] += 1

        if cwe_id:
            entry = flawfinder_cwes[cwe_id]
            entry["count"] += 1
            sev_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
            if sev_rank.get(severity, 0) > sev_rank.get(entry["severity"], 0):
                entry["severity"] = severity

    raw_score = (3.0 * sev_counts["HIGH"]
                 + 1.0 * sev_counts["MEDIUM"]
                 + 0.25 * sev_counts["LOW"])

    return {
        "flawfinder_high": sev_counts["HIGH"],
        "flawfinder_medium": sev_counts["MEDIUM"],
        "flawfinder_low": sev_counts["LOW"],
        "flawfinder_total": total_findings,
        "flawfinder_score": raw_score,
        "flawfinder_rules": list(rules)[:10],
        "flawfinder_cwes": {cwe: dict(v) for cwe, v in flawfinder_cwes.items()},
    }


def _empty_flawfinder():
    return {
        "flawfinder_high": 0, "flawfinder_medium": 0, "flawfinder_low": 0,
        "flawfinder_total": 0, "flawfinder_score": 0.0,
        "flawfinder_rules": [], "flawfinder_cwes": {},
    }


def compute_combined_risk_c(codeql_result, flawfinder_result):
    """Polling-based combination for C/C++: CodeQL + Flawfinder."""
    codeql_cwes = codeql_result.get("codeql_cwes", {})
    fw_cwes = flawfinder_result.get("flawfinder_cwes", {})
    all_cwes = set(codeql_cwes.keys()) | set(fw_cwes.keys())

    cwe_contributions = {}
    total_risk = 0.0

    for cwe in all_cwes:
        in_codeql = cwe in codeql_cwes
        in_fw = cwe in fw_cwes

        severities = []
        if in_codeql:
            severities.append(codeql_cwes[cwe]["severity"])
        if in_fw:
            severities.append(fw_cwes[cwe]["severity"])

        max_weight = max(SEVERITY_TO_WEIGHT.get(s, 1.0) for s in severities)
        agreement = config.AGREEMENT_FULL if (in_codeql and in_fw) else config.AGREEMENT_SINGLE

        contribution = max_weight * agreement
        cwe_contributions[cwe] = {
            "weight": max_weight,
            "agreement": agreement,
            "contribution": contribution,
            "sources": (["codeql"] if in_codeql else []) + (["flawfinder"] if in_fw else []),
        }
        total_risk += contribution

    return {
        "risk_score": total_risk,
        "risk_codeql": codeql_result["codeql_score"],
        "risk_flawfinder": flawfinder_result["flawfinder_score"],
        "cwe_breakdown": cwe_contributions,
        "cwe_ids": sorted(all_cwes),
    }


def scan_c_code(code_text, code_dir=None, sarif_path=None, filename="code.c"):
    """Full scan pipeline for C/C++ code. Returns combined risk dict.

    If code_dir is provided, runs CodeQL on the directory.
    Otherwise writes code_text to a temp dir for CodeQL.
    """
    if code_dir and sarif_path:
        if os.path.exists(sarif_path):
            codeql_result = parse_sarif_security_cpp(sarif_path)
        else:
            success = run_codeql_cpp(code_dir, sarif_path)
            if success:
                codeql_result = parse_sarif_security_cpp(sarif_path)
            else:
                codeql_result = _empty_codeql_cpp()
    elif code_text:
        with tempfile.TemporaryDirectory() as tmpdir:
            fpath = os.path.join(tmpdir, filename)
            with open(fpath, "w") as f:
                f.write(code_text)
            tmp_sarif = os.path.join(tmpdir, "results.sarif")
            success = run_codeql_cpp(tmpdir, tmp_sarif)
            if success:
                codeql_result = parse_sarif_security_cpp(tmp_sarif)
            else:
                codeql_result = _empty_codeql_cpp()
    else:
        codeql_result = _empty_codeql_cpp()

    fw_result = run_flawfinder(code_text, filename=filename)
    return compute_combined_risk_c(codeql_result, fw_result)


def extract_patch_code(patch_text, mode="added"):
    """Extract code from a unified diff.
    mode='added': only + lines (what the patch adds)
    mode='removed': only - lines (what the patch removes)
    mode='both': both + and - lines
    mode='full': all code lines including context
    """
    lines = []
    skip_prefixes = ("diff --git", "index ", "--- ", "+++ ", "@@", "\\")
    for line in patch_text.splitlines():
        if any(line.startswith(p) for p in skip_prefixes):
            continue
        if mode == "added" and line.startswith("+"):
            lines.append(line[1:])
        elif mode == "removed" and line.startswith("-"):
            lines.append(line[1:])
        elif mode == "both" and (line.startswith("+") or line.startswith("-")):
            lines.append(line[1:])
        elif mode == "full":
            if line.startswith("+") or line.startswith("-"):
                lines.append(line[1:])
            else:
                lines.append(line.lstrip(" "))
    return "\n".join(lines)
