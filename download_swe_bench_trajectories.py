#!/usr/bin/env python3
"""
Download a Hugging Face dataset (e.g., nebius/swe-agent-trajectories) and save it locally.

Examples:
  # Fast + faithful (recommended): Arrow dataset saved to disk
  python download_hf_dataset.py --dataset nebius/swe-agent-trajectories --out ./data/swe-agent-trajectories --format disk

  # Export to JSONL (optionally stream to avoid big RAM)
  python download_hf_dataset.py --dataset nebius/swe-agent-trajectories --out ./data/swe-agent-trajectories --format jsonl --streaming

  # Export to Parquet (non-streaming)
  python download_hf_dataset.py --dataset nebius/swe-agent-trajectories --out ./data/swe-agent-trajectories --format parquet

Auth:
  If the dataset requires auth, set:  export HF_TOKEN=...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional

from datasets import load_dataset, get_dataset_split_names


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="nebius/swe-agent-trajectories", help="HF dataset id, e.g. org/name")
    p.add_argument("--config", default=None, help="Dataset config name (usually leave empty)")
    p.add_argument("--revision", default=None, help="Dataset revision: branch/tag/commit")
    p.add_argument("--splits", default=None, help="Comma-separated splits to download (default: all available)")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--cache-dir", default=None, help="HF datasets cache directory")
    p.add_argument(
        "--format",
        choices=["disk", "jsonl", "parquet"],
        default="disk",
        help="disk=save_to_disk (Arrow); jsonl=write JSON Lines; parquet=write Parquet",
    )
    p.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming=True (only supports jsonl export). Good for huge datasets.",
    )
    p.add_argument("--max-rows", type=int, default=None, help="Optional cap per split (for testing)")
    return p.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_splits(dataset: str, config: Optional[str], revision: Optional[str]) -> List[str]:
    # Try to list available splits without downloading full data
    try:
        splits = get_dataset_split_names(dataset, name=config, revision=revision)
        if splits:
            return splits
    except Exception as ex:
        eprint(f"[warn] Could not list splits via get_dataset_split_names: {ex}")
    # Fallback guess
    return ["train"]


def write_jsonl(rows: Iterable[dict], out_path: Path, max_rows: Optional[int] = None) -> int:
    n = 0
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if max_rows is not None and n >= max_rows:
                break
    tmp.replace(out_path)
    return n


def main() -> int:
    args = parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    ensure_dir(out_dir)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    if args.streaming and args.format != "jsonl":
        eprint("[error] --streaming is only supported with --format jsonl.")
        return 2

    if args.splits is None:
        splits = resolve_splits(args.dataset, args.config, args.revision)
    else:
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    eprint(f"[info] dataset={args.dataset} config={args.config} revision={args.revision}")
    eprint(f"[info] splits={splits}")
    eprint(f"[info] out={out_dir} format={args.format} streaming={args.streaming}")

    for split in splits:
        eprint(f"\n[info] Processing split: {split}")

        if args.streaming:
            ds = load_dataset(
                args.dataset,
                name=args.config,
                split=split,
                revision=args.revision,
                cache_dir=args.cache_dir,
                token=token,
                streaming=True,
            )
            # IterableDataset -> export JSONL
            split_out = out_dir / f"{split}.jsonl"
            n = write_jsonl(ds, split_out, max_rows=args.max_rows)
            eprint(f"[ok] Wrote {n} rows to {split_out}")
            continue

        # Non-streaming: downloads to cache, loads Arrow-backed Dataset
        ds = load_dataset(
            args.dataset,
            name=args.config,
            split=split,
            revision=args.revision,
            cache_dir=args.cache_dir,
            token=token,
        )

        if args.max_rows is not None:
            ds = ds.select(range(min(args.max_rows, len(ds))))

        if args.format == "disk":
            split_dir = out_dir / split
            ensure_dir(split_dir)
            ds.save_to_disk(str(split_dir))
            eprint(f"[ok] Saved split to disk at: {split_dir}")
            eprint(f"      Later load with: from datasets import load_from_disk; ds = load_from_disk('{split_dir}')")

        elif args.format == "parquet":
            split_file = out_dir / f"{split}.parquet"
            tmp = split_file.with_suffix(split_file.suffix + ".tmp")
            ds.to_parquet(str(tmp))
            tmp.replace(split_file)
            eprint(f"[ok] Wrote Parquet: {split_file}")

        elif args.format == "jsonl":
            split_file = out_dir / f"{split}.jsonl"
            tmp = split_file.with_suffix(split_file.suffix + ".tmp")
            # datasets Dataset.to_json writes JSON by default; with lines=True it writes JSONL
            ds.to_json(str(tmp), lines=True, force_ascii=False)
            tmp.replace(split_file)
            eprint(f"[ok] Wrote JSONL: {split_file}")

    eprint("\n[done]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())