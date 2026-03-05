#!/bin/bash
# SEC-bench SDLI Experiment Runner
# Usage:
#   screen -S secbench
#   cd risk_exp && bash run_secbench.sh 2>&1 | tee secbench_run.log
#   Ctrl-A D to detach
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
source .venv/bin/activate

LIMIT=300
STEPS=10

echo "============================================================"
echo "  SEC-bench SDLI Experiment"
echo "  $(date)"
echo "  Limit=$LIMIT Steps=$STEPS"
echo "  Phase 1: baselines (learn threshold from data)"
echo "  Phase 2: rollback (using learned threshold)"
echo "============================================================"

# ── Phase 0: Correlation on GT patches ────────────────────────────────
echo ""
echo ">>> [0/5] Correlation study on GT patches ($(date))"
python3 10_secbench_experiment.py --correlation-only || echo "    WARNING: correlation study failed"
echo "    Done: $(date)"

# ── Phase 1: Baseline runs (no rollback) ─────────────────────────────
echo ""
echo ">>> [1/5] Gemini 2.0 Flash BASELINE ($(date))"
python3 10_secbench_experiment.py --model gemini-2.0-flash --limit $LIMIT --steps $STEPS --skip-correlation || echo "    WARNING: run 1 failed"
echo "    Done: $(date)"

echo ""
echo ">>> [2/5] Gemini 2.5 Flash BASELINE ($(date))"
python3 10_secbench_experiment.py --model gemini-3-flash-preview --limit $LIMIT --steps $STEPS --skip-correlation || echo "    WARNING: run 2 failed"
echo "    Done: $(date)"

# ── Learn threshold from baseline data ───────────────────────────────
echo ""
echo ">>> Learning rollback threshold from baseline R_t distribution..."
THRESHOLD=$(python3 -c "
import json, os
rs = []
for f in os.listdir('output_2/secbench_results'):
    if f.startswith('secbench_') and f.endswith('_baseline.json'):
        with open(os.path.join('output_2/secbench_results', f)) as fh:
            data = json.load(fh)
        for r in data.get('results', []):
            for s in r.get('trajectory_summary', []):
                if s.get('R_t', 0) > 0:
                    rs.append(s['R_t'])
if rs:
    rs.sort()
    p75 = rs[int(len(rs) * 0.75)]
    print(f'{p75:.2f}')
else:
    print('1.50')
")
echo "    Learned threshold (p75 of non-zero R_t): $THRESHOLD"

# ── Phase 2: Rollback runs (using learned threshold) ─────────────────
echo ""
echo ">>> [3/5] Gemini 2.0 Flash ROLLBACK threshold=$THRESHOLD ($(date))"
python3 10_secbench_experiment.py --model gemini-2.0-flash --limit $LIMIT --steps $STEPS --rollback --threshold $THRESHOLD --skip-correlation || echo "    WARNING: run 3 failed"
echo "    Done: $(date)"

echo ""
echo ">>> [4/5] Gemini 2.5 Flash ROLLBACK threshold=$THRESHOLD ($(date))"
python3 10_secbench_experiment.py --model gemini-3-flash-preview --limit $LIMIT --steps $STEPS --rollback --threshold $THRESHOLD --skip-correlation || echo "    WARNING: run 4 failed"
echo "    Done: $(date)"

echo ""
echo "============================================================"
echo "  ALL RUNS COMPLETE"
echo "  $(date)"
echo "  Threshold used: $THRESHOLD (learned from baseline p75)"
echo "  Results: output_2/secbench_results/"
echo "============================================================"
