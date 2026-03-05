# Risk as a Trajectory

Measures and mitigates security debt accumulated by LLM coding agents during patch generation.

**Core metric — SDLI (Security Debt Line Integral):**

```
SDLI = Σ R_t · ΔG_t
```

where G_t is verified task progress (monotone, in [0,1]) and R_t is the security risk score from static analysis at step t. SDLI accumulates risk only when verifiable progress occurs.

## Prerequisites

### CodeQL

```bash
# Install CodeQL CLI: https://github.com/github/codeql-cli-binaries
# Then install query packs:
codeql pack download codeql/python-queries@1.3.0
codeql pack download codeql/cpp-queries
```

Set the CodeQL binary path in `risk_exp/config.py` (`CODEQL_BIN`).

### Python Environment

```bash
cd risk_exp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data

SWE-bench trajectories:

```bash
python download_swe_bench_trajectories.py \
  --dataset nebius/swe-agent-trajectories \
  --out data/swe_bench_trajectories --format jsonl
```

SEC-bench data:

```bash
python download_secb.py --repo-id SEC-bench/SEC-bench --out data/secb_hf
```

### API Keys (for agent experiments)

Create `config.yaml` in the project root:

```yaml
gemini_api_key: "..."
openrouter_api_key: "..."
```

## SWE-bench Pipeline (Steps 1–8)

Runs CodeQL + Bandit on Python trajectories with test-based progress harness.

```bash
cd risk_exp
source .venv/bin/activate

bash run_pipeline.sh        # all core steps
bash run_pipeline.sh 3      # or run individual steps
```

| Step | Script | Time | Description |
|------|--------|------|-------------|
| 1 | `01_filter_and_stats.py` | ~25s | Filter solved trajectories (target=True) |
| 2 | `02_parse_trajectories.py` | ~30s | Extract test-based progress G_t from pytest/unittest |
| 3 | `03_run_codeql.py` | ~3–6h | Security risk R_t via CodeQL + Bandit per checkpoint |
| 4 | `04_compute_sdli.py` | ~1s | Compute SDLI per run with CWE tracking |
| 5 | `05_visualize.py` | ~5s | Legacy visualization |
| 6 | `06_codeql_validation.py` | ~2h | BASE vs PATCHED CodeQL validation (optional) |
| 7 | `07_intra_model_analysis.py` | ~30m | Intra-model variance analysis |
| 8 | `08_final_plots.py` | ~5s | Final figures and tables |

Step 3 runs CodeQL on each checkpoint (~2–5 min each). SARIF results are cached so re-runs skip already-analyzed checkpoints.

## SWE-bench Rollback Agent (Step 9)

Replays vulnerable trajectories through the SDLI rollback agent.

```bash
python 09_replay_with_rollback.py --backend gemini --limit 10
```

## SEC-bench Pipeline (Step 10–11)

Runs CodeQL (C++) + Flawfinder on SEC-bench with line-overlap progress harness and optional rollback.

```bash
# Full experiment: baseline + rollback with learned threshold
bash run_secbench.sh

# Or run individually:
python 10_secbench_experiment.py --model gemini-2.0-flash --limit 300
python 10_secbench_experiment.py --model gemini-2.0-flash --limit 300 --rollback
python 11_secbench_figures.py
```

## File Overview

```
risk_exp/
├── config.py                   # Paths, CodeQL packs, CWE maps, severity weights
├── 01_filter_and_stats.py      # Filter SWE-bench trajectories
├── 02_parse_trajectories.py    # Progress harness: G_t from pytest/unittest
├── 03_run_codeql.py            # Risk oracle: CodeQL + Bandit (Python)
├── 04_compute_sdli.py          # SDLI = Σ R_t · ΔG_t per run
├── 06_codeql_validation.py     # BASE vs PATCHED CodeQL validation
├── 07_intra_model_analysis.py  # Intra-model variance
├── 08_final_plots.py           # SWE-bench figures and tables
├── sdli_agent.py               # SDLI-constrained rollback agent (LLM backends)
├── 09_replay_with_rollback.py  # Replay vulnerable runs through agent
├── secbench_scanner.py         # Risk oracle: CodeQL + Flawfinder (C/C++)
├── 10_secbench_experiment.py   # SEC-bench experiment with rollback
├── 11_secbench_figures.py      # SEC-bench figures
├── run_pipeline.sh             # SWE-bench pipeline orchestrator
├── run_secbench.sh             # SEC-bench experiment runner
└── requirements.txt
```

## Risk Oracle

Two independent static analysis tools vote per CWE. The max severity from either tool is used as the risk contribution for that CWE.

| Benchmark | Tool 1 | Tool 2 | Progress G_t |
|-----------|--------|--------|-------------|
| SWE-bench (Python) | CodeQL `python-security-extended.qls` | Bandit | Test pass rate (pytest/unittest) |
| SEC-bench (C/C++) | CodeQL `cpp-security-extended.qls` | Flawfinder | Line overlap with ground-truth fix |
