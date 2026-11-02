#!/usr/bin/env python3
"""Delete rebuildable files to free disk space.

NEVER touches data/raw/ - the extracted logs and labels are the one thing
that is expensive to get back, so they are explicitly protected.

    python scripts/clean_cache.py                 # show what would go, then ask
    python scripts/clean_cache.py --what cache    # only the embedding cache
    python scripts/clean_cache.py --yes           # skip the confirmation

Groups:
  processed  data/processed/*.parquet   (re-parsed from raw in seconds/minutes)
  cache      data/cache/*              (embeddings; recomputed by the model)
  results    results/*                 (scenario outputs and exported figures)
  pycache    __pycache__ folders and .pytest_cache
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT, human, load_config, print_disk_status  # noqa: E402

GROUPS = ("processed", "cache", "results", "pycache")


def collect(group: str, cfg: dict) -> list[Path]:
    """List the paths that belong to one cleanup group."""
    if group == "processed":
        root = PROJECT_ROOT / cfg["paths"]["processed"]
        return sorted(root.glob("*.parquet")) if root.is_dir() else []
    if group == "cache":
        root = PROJECT_ROOT / cfg["paths"]["cache"]
        return sorted(p for p in root.iterdir()) if root.is_dir() else []
    if group == "results":
        root = PROJECT_ROOT / cfg["paths"]["results"]
        return sorted(p for p in root.iterdir()) if root.is_dir() else []
    if group == "pycache":
        out = [p for p in PROJECT_ROOT.rglob("__pycache__") if ".venv" not in p.parts]
        out += [p for p in PROJECT_ROOT.glob(".pytest_cache")]
        return sorted(out)
    raise ValueError(group)


def size_of(path: Path) -> int:
    from src.utils import dir_size

    return dir_size(path)


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", nargs="*", choices=GROUPS, default=list(GROUPS),
                    help=f"which groups to clean (default: all of {', '.join(GROUPS)})")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = ap.parse_args()

    raw_dir = PROJECT_ROOT / cfg["paths"]["raw"]
    print("=" * 72)
    print("CLEAN CACHE")
    print("=" * 72)
    print(f"PROTECTED (never touched): {raw_dir}")
    print_disk_status()

    plan: dict[str, list[Path]] = {}
    total = 0
    for group in args.what:
        paths = collect(group, cfg)
        # Safety net: refuse anything that lives inside data/raw.
        paths = [p for p in paths if raw_dir not in p.parents and p != raw_dir]
        if paths:
            plan[group] = paths
            total += sum(size_of(p) for p in paths)

    if not plan:
        print("\nNothing to clean.")
        return 0

    print("\nWOULD DELETE:")
    for group, paths in plan.items():
        gsize = sum(size_of(p) for p in paths)
        print(f"\n  [{group}]  {len(paths)} item(s), {human(gsize)}")
        for p in paths[:12]:
            print(f"      {human(size_of(p)):>10}  {p.relative_to(PROJECT_ROOT)}")
        if len(paths) > 12:
            print(f"      ... and {len(paths) - 12} more")
    print(f"\n  TOTAL TO FREE: {human(total)}")

    if not args.yes:
        answer = input("\nDelete these files? type 'yes' to confirm: ").strip().lower()
        if answer != "yes":
            print("Cancelled - nothing was deleted.")
            return 1

    freed = 0
    for group, paths in plan.items():
        for p in paths:
            size = size_of(p)
            try:
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
                freed += size
            except OSError as exc:
                print(f"  could not delete {p}: {exc}")
    print(f"\nFreed {human(freed)}.")
    print_disk_status()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
