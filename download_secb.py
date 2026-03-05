#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", default="SEC-bench/SEC-bench", help="Hugging Face repo id (datasets/...).")
    p.add_argument("--repo-type", default="dataset", choices=["dataset", "model", "space"], help="Repo type.")
    p.add_argument("--revision", default="main", help="Git revision/branch/tag/commit (default: main).")
    p.add_argument("--out", required=True, help="Output directory to store the snapshot.")
    p.add_argument("--token", default=None, help="HF token (or set env HF_TOKEN).")
    p.add_argument("--include", nargs="*", default=None, help="Allowlist glob patterns, e.g. data/**.json")
    p.add_argument("--exclude", nargs="*", default=None, help="Blocklist glob patterns.")
    p.add_argument("--symlinks", action="store_true",
                   help="Use HF cache + symlinks into --out (saves space). Default: copy files.")
    return p.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise RuntimeError(f"Not a directory: {path}")


def main() -> int:
    args = parse_args()

    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    out_dir = Path(args.out).expanduser().resolve()
    ensure_dir(out_dir)

    # If symlinks=False, huggingface_hub will copy the files into local_dir (still uses cache under the hood).
    local_dir_use_symlinks = True if args.symlinks else False

    try:
        snapshot_path = snapshot_download(
            repo_id=args.repo_id,
            repo_type=args.repo_type,
            revision=args.revision,
            local_dir=str(out_dir),
            local_dir_use_symlinks=local_dir_use_symlinks,
            allow_patterns=args.include,
            ignore_patterns=args.exclude,
            token=token,
            resume_download=True,
        )
    except Exception as e:
        print(f"[ERROR] download failed: {e}", file=sys.stderr)
        return 2

    print(f"[OK] Downloaded snapshot to: {snapshot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())