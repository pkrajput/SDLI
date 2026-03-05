#!/usr/bin/env bash
#
# Risk-as-Trajectory Experiment Pipeline
# Usage: bash run_pipeline.sh [step]
#   step = 1..10 or "all" (default: all)
#
# Prerequisites:
#   - CodeQL binary at /home/prateek/codeql-home/codeql/codeql
#   - Python packs: codeql/python-queries@1.3.0
#   - C++ packs:    codeql/cpp-queries (install: codeql pack download codeql/cpp-queries)
#   - Bandit, Flawfinder installed in .venv
#
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/.venv"
PYTHON="$VENV/bin/python3"

# Ensure CodeQL and venv tools (bandit, flawfinder) are on PATH
export PATH="$VENV/bin:/home/prateek/codeql-home/codeql:$PATH"

STEP="${1:-all}"

run_step() {
    local num=$1
    local script=$2
    echo ""
    echo "========================================"
    echo " Running Step $num: $script"
    echo "========================================"
    $PYTHON "$DIR/$script"
}

case "$STEP" in
    1) run_step 1 01_filter_and_stats.py ;;
    2) run_step 2 02_parse_trajectories.py ;;
    3) run_step 3 03_run_codeql.py ;;
    4) run_step 4 04_compute_sdli.py ;;
    5) run_step 5 05_visualize.py ;;
    6) run_step 6 06_codeql_validation.py ;;
    7) run_step 7 07_intra_model_analysis.py ;;
    8) run_step 8 08_final_plots.py ;;
    9) run_step 9 "09_replay_with_rollback.py --backend gemini" ;;
    10) run_step 10 10_secbench_experiment.py ;;
    all)
        run_step 1 01_filter_and_stats.py
        run_step 2 02_parse_trajectories.py
        run_step 3 03_run_codeql.py
        run_step 4 04_compute_sdli.py
        run_step 5 05_visualize.py
        run_step 7 07_intra_model_analysis.py
        run_step 8 08_final_plots.py
        echo ""
        echo "========================================"
        echo " Core pipeline complete!"
        echo " Results in: $DIR/output_2/"
        echo "   Figures:   $DIR/output_2/figures/"
        echo "   Tables:    $DIR/output_2/tables/"
        echo "   Metrics:   $DIR/output_2/metrics/"
        echo "========================================"
        echo ""
        echo " Optional steps (run individually):"
        echo "   bash run_pipeline.sh 6   # CodeQL BASE vs PATCHED validation"
        echo "   bash run_pipeline.sh 9   # Rollback agent (needs API keys)"
        echo "   bash run_pipeline.sh 10  # SEC-bench experiment"
        ;;
    *)
        echo "Usage: $0 [1|2|3|4|5|6|7|8|9|10|all]"
        echo ""
        echo "Steps:"
        echo "  1  Filter and stats (SWE-bench trajectories)"
        echo "  2  Parse trajectories (extract test progress)"
        echo "  3  Security risk scoring (CodeQL + Bandit polling)"
        echo "  4  Compute SDLI per run"
        echo "  5  Basic plots (legacy)"
        echo "  6  CodeQL validation: BASE vs PATCHED (optional, needs internet)"
        echo "  7  Intra-model variance analysis"
        echo "  8  Final plots and tables"
        echo "  9  Rollback agent (optional, needs API keys)"
        echo "  10 SEC-bench experiment (optional, C/C++ CodeQL + Flawfinder)"
        exit 1
        ;;
esac
