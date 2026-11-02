#!/usr/bin/env python3
"""Show how much disk space each part of the project uses.

    python scripts/disk_report.py            # summary per data folder
    python scripts/disk_report.py --detail   # also the biggest files
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT, dir_size, human, load_config, print_disk_status  # noqa: E402


def biggest_files(root: Path, n: int = 15):
    """The n largest files under root, as (size, path) pairs."""
    files = []
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                files.append((p.stat().st_size, p))
        except OSError:
            pass
    files.sort(reverse=True)
    return files[:n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detail", action="store_true", help="also list the biggest files")
    ap.add_argument("--top", type=int, default=15, help="how many files to list with --detail")
    args = ap.parse_args()

    cfg = load_config()
    print("=" * 72)
    print(f"DISK REPORT - {PROJECT_ROOT}")
    print("=" * 72)
    print_disk_status()

    # The folders worth watching, with a note on whether they are precious.
    folders = [
        (cfg["paths"]["raw"], "raw logs - EXTRACTED DATA, do not delete lightly"),
        (cfg["paths"]["processed"], "parsed Parquet files - rebuildable from raw"),
        (cfg["paths"]["cache"], "embeddings and temp files - rebuildable"),
        (cfg["paths"]["results"], "scenario results and exported figures"),
        (".venv", "Python virtual environment"),
    ]

    print(f"\n{'size':>12}  {'files':>7}  folder")
    print("-" * 72)
    total = 0
    for rel, note in folders:
        path = PROJECT_ROOT / rel
        size = dir_size(path)
        total += size
        n = sum(1 for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0
        mark = "" if path.exists() else "  (missing)"
        print(f"{human(size):>12}  {n:>7}  {rel}{mark}")
        print(f"{'':>12}  {'':>7}    -> {note}")

    print("-" * 72)
    print(f"{human(total):>12}  listed folders")
    print(f"{human(dir_size(PROJECT_ROOT)):>12}  WHOLE PROJECT FOLDER")

    # Sub-breakdown of the raw folder, which is the one that grows.
    raw = PROJECT_ROOT / cfg["paths"]["raw"]
    if raw.is_dir():
        children = sorted(
            ((dir_size(p), p) for p in raw.iterdir()), reverse=True
        )
        if children:
            print(f"\nInside {cfg['paths']['raw']}/:")
            for size, p in children:
                print(f"  {human(size):>12}  {p.name}")

    if args.detail:
        print(f"\n{args.top} BIGGEST FILES IN THE PROJECT (excluding .venv)")
        for size, p in biggest_files(PROJECT_ROOT, args.top * 3):
            if ".venv" in p.parts:
                continue
            print(f"  {human(size):>12}  {p.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
