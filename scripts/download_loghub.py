#!/usr/bin/env python3
"""Download the Loghub datasets, smallest first, with disk-space checks.

    python scripts/download_loghub.py --samples        # BGL_2k + HDFS_2k (tiny)
    python scripts/download_loghub.py --full bgl       # full BGL  (54 MB zip -> 708 MB)
    python scripts/download_loghub.py --full hdfs      # full HDFS (174 MB zip -> 1.5 GB)

Nothing is ever deleted automatically: after a successful extraction the
script prints the command to remove the zip and lets you decide.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import check_space, human, load_config, print_disk_status, project_path  # noqa: E402

GITHUB_RAW = "https://raw.githubusercontent.com/logpai/loghub/master"

# The small sample files plus the HDFS block labels, all from GitHub.
SAMPLES = {
    "BGL_2k.log": f"{GITHUB_RAW}/BGL/BGL_2k.log",
    "HDFS_2k.log": f"{GITHUB_RAW}/HDFS/HDFS_2k.log",
    # Per-block HDFS ground truth (18 MB); the loghub repo does not carry
    # it, so we take it from loglizer, the same authors' companion repo.
    "anomaly_label.csv": (
        "https://raw.githubusercontent.com/logpai/loglizer/master/data/HDFS/anomaly_label.csv"
    ),
}

# Full datasets live on Zenodo record 8196385.
ZENODO = "https://zenodo.org/records/8196385/files"
FULL = {
    "bgl": {
        "zip": "BGL.zip",
        "url": f"{ZENODO}/BGL.zip?download=1",
        "zip_bytes": 54 * 1024**2,
        "extracted_bytes": 710 * 1024**2,
        "keep": ["BGL.log"],
    },
    "hdfs": {
        "zip": "HDFS_v1.zip",
        "url": f"{ZENODO}/HDFS_v1.zip?download=1",
        "zip_bytes": 174 * 1024**2,
        "extracted_bytes": 1600 * 1024**2,
        "keep": ["HDFS.log", "anomaly_label.csv"],
    },
}


def download(url: str, target: Path, expected_bytes: int | None = None) -> Path:
    """Stream a URL to disk in chunks, with a disk check up front."""
    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    if expected_bytes:
        check_space(expected_bytes, target.parent, what=f"downloading {target.name}")
    print(f"[download] {url}\n        -> {target}")
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        with open(target, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                fh.write(chunk)
                done += len(chunk)
                if total and done % (20 * 1024**2) < 1024**2:
                    print(f"           {human(done)} / {human(total)}", flush=True)
    print(f"[download] done: {human(target.stat().st_size)}")
    return target


def get_samples(cfg: dict) -> None:
    raw = project_path(cfg["paths"]["raw"])
    print("=" * 72)
    print("LOGHUB SAMPLES (BGL_2k, HDFS_2k, HDFS block labels)")
    print("=" * 72)
    print_disk_status(raw)
    for name, url in SAMPLES.items():
        target = raw / name
        if target.exists():
            print(f"[skip] {name} already present ({human(target.stat().st_size)})")
            continue
        download(url, target)


def get_full(cfg: dict, which: str) -> None:
    spec = FULL[which]
    raw = project_path(cfg["paths"]["raw"])
    zip_path = raw / spec["zip"]

    print("=" * 72)
    print(f"FULL {which.upper()} DATASET")
    print("=" * 72)
    # The zip and the extracted files live on disk at the same time.
    check_space(
        spec["zip_bytes"] + spec["extracted_bytes"], raw, what=f"full {which} download+extract"
    )

    if zip_path.exists():
        print(f"[skip] {spec['zip']} already downloaded ({human(zip_path.stat().st_size)})")
    else:
        download(spec["url"], zip_path, spec["zip_bytes"])

    print(f"\n[extract] only {spec['keep']} from {spec['zip']}")
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if Path(info.filename).name not in spec["keep"]:
                continue
            target = raw / Path(info.filename).name
            check_space(info.file_size, raw, what=f"extracting {target.name}")
            import shutil

            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            print(f"  {human(target.stat().st_size):>10}  {target.name}")
            extracted.append(target)

    if not extracted:
        print("Nothing matched - do NOT delete the zip.")
        return

    print(f"\n[verify] {len(extracted)} file(s) extracted:")
    for p in extracted:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            first = fh.readline().strip()[:90]
        print(f"  {p.name}: first line = {first!r}")

    print("\nExtraction looks good. The zip is no longer needed:")
    print(f"    {zip_path}  ({human(zip_path.stat().st_size)})")
    print("I will NOT delete it for you. When you are ready, run:")
    print(f"    rm '{zip_path}'")
    print("\nRemember to point config.yaml at the full file, e.g.")
    print(f"    datasets.{which}.log_file: {spec['keep'][0]}")
    print_disk_status(raw)


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", action="store_true", help="download the small 2k samples")
    ap.add_argument("--full", choices=sorted(FULL), help="download a full dataset")
    args = ap.parse_args()
    if not args.samples and not args.full:
        ap.error("choose --samples and/or --full {bgl,hdfs}")
    if args.samples:
        get_samples(cfg)
    if args.full:
        get_full(cfg, args.full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
