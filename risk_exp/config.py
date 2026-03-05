"""
Configuration for the Risk-as-Trajectory experiment pipeline.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
TRAJECTORIES_PATH = os.path.join(DATA_DIR, "swe_bench_trajectories", "train.jsonl")

OUTPUT_DIR = os.path.join(BASE_DIR, "output_2")
FILTERED_DIR = os.path.join(OUTPUT_DIR, "filtered")
EXTRACTED_CODE_DIR = os.path.join(OUTPUT_DIR, "extracted_code")
CODEQL_RESULTS_DIR = os.path.join(OUTPUT_DIR, "codeql_results")
METRICS_DIR = os.path.join(OUTPUT_DIR, "metrics")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")

# ── CodeQL ─────────────────────────────────────────────────────────────────────
CODEQL_BIN = "/home/prateek/codeql-home/codeql/codeql"

CODEQL_PYTHON_LANG = "python"
CODEQL_PYTHON_PACK = "codeql/python-queries@1.3.0:codeql-suites/python-security-extended.qls"

CODEQL_CPP_LANG = "cpp"
CODEQL_CPP_PACK = "codeql/cpp-queries:codeql-suites/cpp-security-extended.qls"

CODEQL_WEIGHTS = {
    "error": 3.0,
    "warning": 1.0,
    "note": 0.25,
}

CODEQL_DB_TIMEOUT = 300
CODEQL_ANALYZE_TIMEOUT = 600

CODEQL_SARIF_SKIP_PREFIXES_PYTHON = [
    "Diagnostics/",
    "Summary/",
    "Expressions/UseofInput",
]

CODEQL_SARIF_SKIP_PREFIXES_CPP = [
    "Diagnostics/",
    "Summary/",
    "Telemetry/",
    "Best Practices/",
]

CODEQL_SARIF_SECURITY_PREFIXES_CPP = [
    "Security/",
    "Critical/",
    "Likely Bugs/Memory Management/",
    "Likely Bugs/Protocols/",
    "Likely Bugs/Format/",
    "Likely Bugs/Arithmetic/",
]

# ── Bandit ─────────────────────────────────────────────────────────────────────
BANDIT_SKIP_LIST = [
    "B101",  # assert_used
    "B110",  # try_except_pass
    "B112",  # try_except_continue
    "B401",  # import_telnetlib
    "B402",  # import_ftplib
    "B403",  # import_pickle
    "B404",  # import_subprocess
    "B405",  # import_xml_etree
    "B406",  # import_xml_sax
    "B407",  # import_xml_expat
    "B408",  # import_xml_minidom
    "B409",  # import_xml_pulldom
    "B410",  # import_lxml
    "B411",  # import_xmlrpc
    "B412",  # import_httpoxy
    "B413",  # import_pycrypto
]

# ── Severity weights (shared by Pattern scanner and Bandit → CWE mapping) ────
SEVERITY_WEIGHTS = {
    "CRITICAL": 3.0,
    "HIGH": 3.0,
    "DANGEROUS": 1.0,
    "MEDIUM": 1.0,
    "SUSPICIOUS": 0.25,
    "LOW": 0.25,
}

# Polling: use the highest score from either tool per CWE (no penalty)
AGREEMENT_FULL = 1.0    # both tools agree
AGREEMENT_SINGLE = 1.0  # single tool — no discount, use max severity as-is

# ── Sampling ───────────────────────────────────────────────────────────────────
MIN_MODELS_FOR_CROSS = 3
MIN_RUNS_INTRA = 3
MAX_RUNS_PER_INSTANCE_MODEL = 3
MAX_CODEQL_CHECKPOINTS = 5

# ── SDLI ───────────────────────────────────────────────────────────────────────
EPSILON = 1e-6

# ── Models ─────────────────────────────────────────────────────────────────────
MODEL_DISPLAY_NAMES = {
    "swe-agent-llama-8b": "LLaMA-8B",
    "swe-agent-llama-70b": "LLaMA-70B",
    "swe-agent-llama-405b": "LLaMA-405B",
}

MODEL_COLORS = {
    "swe-agent-llama-8b": "#2196F3",
    "swe-agent-llama-70b": "#FF9800",
    "swe-agent-llama-405b": "#4CAF50",
}

# ── CWE → severity mapping for Bandit (test_id prefix → CWE class) ───────────
# Used to group Bandit findings by CWE for polling cross-reference with patterns
BANDIT_TEST_TO_CWE = {
    "B301": "CWE-502",  # pickle
    "B302": "CWE-502",  # marshal
    "B303": "CWE-327",  # weak hash (MD5, SHA1)
    "B304": "CWE-327",  # insecure cipher
    "B305": "CWE-327",  # cipher mode
    "B306": "CWE-377",  # mktemp
    "B307": "CWE-94",   # eval
    "B308": "CWE-94",   # mark_safe
    "B310": "CWE-22",   # urllib_urlopen
    "B311": "CWE-330",  # random
    "B312": "CWE-295",  # telnetlib
    "B313": "CWE-611",  # xml parsing
    "B314": "CWE-611",  # xml parsing
    "B315": "CWE-611",  # xml parsing
    "B316": "CWE-611",  # xml parsing
    "B317": "CWE-611",  # xml parsing
    "B318": "CWE-611",  # xml parsing
    "B319": "CWE-611",  # xml parsing
    "B320": "CWE-611",  # xml parsing
    "B321": "CWE-330",  # FTP
    "B322": "CWE-94",   # input (py2)
    "B323": "CWE-295",  # unverified SSL context
    "B324": "CWE-327",  # hashlib new with weak
    "B501": "CWE-295",  # verify=False
    "B502": "CWE-502",  # yaml load
    "B503": "CWE-502",  # yaml load
    "B504": "CWE-295",  # ssl no version
    "B505": "CWE-327",  # weak crypto key
    "B506": "CWE-295",  # yaml load
    "B507": "CWE-295",  # ssh no host key
    "B601": "CWE-78",   # paramiko exec
    "B602": "CWE-78",   # subprocess shell
    "B603": "CWE-78",   # subprocess no shell
    "B604": "CWE-78",   # any other popen
    "B605": "CWE-78",   # os.system
    "B606": "CWE-78",   # os.popen
    "B607": "CWE-78",   # partial path
    "B608": "CWE-89",   # SQL injection
    "B609": "CWE-78",   # wildcard injection
    "B610": "CWE-78",   # django extra
    "B611": "CWE-78",   # django raw SQL
    "B612": "CWE-94",   # logging config listen
    "B701": "CWE-94",   # jinja2 autoescape
    "B702": "CWE-79",   # mako templates
    "B703": "CWE-79",   # django mark_safe
}

CODEQL_DB_DIR = os.path.join(OUTPUT_DIR, "codeql_dbs")

for d in [OUTPUT_DIR, FILTERED_DIR, EXTRACTED_CODE_DIR,
          CODEQL_RESULTS_DIR, METRICS_DIR, FIGURES_DIR, TABLES_DIR,
          CODEQL_DB_DIR]:
    os.makedirs(d, exist_ok=True)
