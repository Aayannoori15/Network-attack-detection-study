#!/usr/bin/env python3
"""Selectively extract the text logs we need from an AIT V2.0 testbed zip.

The full russellmitchell.zip is 6.6 GB, almost all of it packet captures
that this project never reads. This script never unzips the whole thing:
it lists the archive, picks only the files we need, and streams them out
one by one.

What gets extracted
  * gather/<host>/logs/...  : auth logs, syslog, Apache access/error logs
  * labels/...              : the complete label folder (small, ground truth)
  * processing/config/servers.yml and dataset.yml (host list + sim times)
Everything else - above all .pcap / .pcapng - is skipped.

Two ways to run it
  1. From a zip you already downloaded:
         python scripts/extract_ait.py --zip data/raw/russellmitchell.zip
  2. Straight from Zenodo, WITHOUT downloading the 6.6 GB zip first
     (Zenodo supports HTTP range requests, so only the needed members
     travel over the network):
         python scripts/extract_ait.py --remote

Useful flags
  --list-only          just print the archive inventory, extract nothing
  --no-trim            keep every log line (default: trim to sim time)
  --max-file-mb N      refuse any single log file larger than N MB (default 200)
  --out DIR            output folder (default data/raw/ait/<testbed>)
"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Allow "python scripts/extract_ait.py" from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.loaders import compile_log_sources, match_source  # noqa: E402
from src.utils import check_space, dir_size, human, load_config, print_disk_status  # noqa: E402

ZENODO_RECORD = "5789064"
ZENODO_URL = (
    f"https://zenodo.org/records/{ZENODO_RECORD}/files/russellmitchell.zip?download=1"
)

# ----------------------------------------------------------------------
# Which members of the archive we want
# ----------------------------------------------------------------------
# The log-source patterns and the wanted config files both come from
# config.yaml, so this script and src/loaders.py can never disagree.
_CFG = load_config()
_AIT = _CFG["datasets"]["ait"]
COMPILED_LOGS = compile_log_sources(_AIT["log_sources"])
WANTED_CONFIGS = tuple(_AIT.get("extract_config_files", []))

# Binary / bulky things we never want, whatever folder they sit in.
SKIP_SUFFIXES = (
    ".pcap", ".pcapng", ".cap", ".pcap.gz",
    ".zip", ".tar", ".tgz", ".tar.gz", ".7z", ".rar",
    ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".mp4",
    ".db", ".sqlite", ".bin", ".img", ".iso", ".so", ".exe",
)


def classify(name: str) -> Tuple[Optional[str], str]:
    """Decide what to do with one archive member.

    Returns (kind, reason) where kind is one of
    "log", "label", "config" or None (skip).
    """
    if name.endswith("/"):
        return None, "directory"
    lower = name.lower()
    if lower.endswith(SKIP_SUFFIXES):
        return None, "binary/bulky file"

    parts = name.split("/")

    # The whole labels folder is kept - it is our ground truth and it is
    # small (about 12 MB for russellmitchell).
    if "labels" in parts:
        return "label", "label file"

    # Host list and simulation start/end times.
    if any(name.endswith(c) for c in WANTED_CONFIGS):
        return "config", "config file"

    # Text logs, but only the ones we actually parse, and only under gather/.
    if "gather" in parts:
        source = match_source(name, COMPILED_LOGS)
        if source is not None:
            return "log", f"{source} log"
        return None, "log/other file under gather (not read by this project)"

    return None, "not needed (environment/, rules/, processing/ internals)"


# ----------------------------------------------------------------------
# Reading a remote zip without downloading it
# ----------------------------------------------------------------------
class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file object backed by HTTP range requests.

    zipfile only needs seek()+read() to work, and a zip's table of
    contents sits at the END of the file. So with range requests we can
    read the file list and then pull out just the members we want.
    """

    def __init__(self, url: str, session=None):
        import requests  # imported here so --zip mode needs no network libs

        self.url = url
        self.session = session or requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=60)
        head.raise_for_status()
        if head.headers.get("Accept-Ranges", "").lower() != "bytes":
            # Zenodo answers range GETs even when HEAD omits the header,
            # so we verify with a tiny probe instead of giving up.
            probe = self.session.get(
                url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60
            )
            if probe.status_code != 206:
                raise RuntimeError(
                    "The server does not support HTTP range requests; "
                    "use --zip with a downloaded file instead."
                )
            probe.close()
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.bytes_fetched = 0

    # --- the methods zipfile relies on -------------------------------
    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, buf) -> int:
        want = len(buf)
        if want == 0 or self.pos >= self.size:
            return 0
        end = min(self.pos + want - 1, self.size - 1)
        resp = self.session.get(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end}"},
            stream=True,
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.content
        buf[: len(data)] = data
        self.pos += len(data)
        self.bytes_fetched += len(data)
        return len(data)


def open_archive(args) -> Tuple[zipfile.ZipFile, Optional[HttpRangeFile]]:
    """Open the zip either from disk or straight from Zenodo."""
    if args.remote:
        print(f"[remote] reading archive over HTTP from\n          {args.url}")
        raw = HttpRangeFile(args.url)
        print(f"[remote] archive size: {human(raw.size)} (we will fetch only a slice)")
        # Buffer size is a trade-off: a big buffer means fewer HTTP
        # requests, but every small file then over-fetches up to one
        # buffer. 1 MB keeps both the request count and the wasted
        # bytes low.
        buffered = io.BufferedReader(raw, buffer_size=int(args.buffer_mb * 1024 * 1024))
        return zipfile.ZipFile(buffered), raw
    zip_path = Path(args.zip)
    if not zip_path.exists():
        raise SystemExit(f"Zip not found: {zip_path}\nEither download it or use --remote.")
    print(f"[local] reading archive {zip_path} ({human(zip_path.stat().st_size)})")
    return zipfile.ZipFile(zip_path), None


# ----------------------------------------------------------------------
# Step (a): inventory
# ----------------------------------------------------------------------
def print_inventory(zf: zipfile.ZipFile, top_n: int = 25) -> List[zipfile.ZipInfo]:
    """List everything in the archive, grouped by folder and by file type."""
    infos = [i for i in zf.infolist() if not i.is_dir()]
    print(f"\n{'='*72}\nARCHIVE INVENTORY - {len(infos)} files\n{'='*72}")

    by_folder: Dict[str, List[int]] = defaultdict(lambda: [0, 0])  # [count, bytes]
    by_ext: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    total = 0
    for i in infos:
        total += i.file_size
        # Group by the first two path levels, which is where AIT splits
        # gather / labels / rules / processing.
        parts = i.filename.split("/")
        folder = "/".join(parts[:2]) if len(parts) > 2 else (parts[0] or "/")
        by_folder[folder][0] += 1
        by_folder[folder][1] += i.file_size
        ext = Path(i.filename).suffix.lower() or "(no extension)"
        by_ext[ext][0] += 1
        by_ext[ext][1] += i.file_size

    print(f"\nBY FOLDER (top {top_n} by size)")
    print(f"  {'files':>7}  {'uncompressed':>13}  folder")
    for folder, (cnt, size) in sorted(by_folder.items(), key=lambda kv: -kv[1][1])[:top_n]:
        print(f"  {cnt:>7}  {human(size):>13}  {folder}")

    print(f"\nBY FILE TYPE (top {top_n} by size)")
    print(f"  {'files':>7}  {'uncompressed':>13}  extension")
    for ext, (cnt, size) in sorted(by_ext.items(), key=lambda kv: -kv[1][1])[:top_n]:
        print(f"  {cnt:>7}  {human(size):>13}  {ext}")

    print(f"\nTOTAL uncompressed: {human(total)}")
    return infos


def plan_extraction(infos: Iterable[zipfile.ZipInfo], max_file_bytes: int):
    """Split the member list into what we take and what we skip."""
    selected: List[Tuple[zipfile.ZipInfo, str]] = []
    skipped_bytes = 0
    skip_reasons: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    oversize: List[zipfile.ZipInfo] = []

    for i in infos:
        kind, reason = classify(i.filename)
        if kind is None:
            skipped_bytes += i.file_size
            skip_reasons[reason][0] += 1
            skip_reasons[reason][1] += i.file_size
            continue
        # Guard against one unexpectedly huge "text" file.
        if kind == "log" and i.file_size > max_file_bytes:
            oversize.append(i)
            skip_reasons["log file above --max-file-mb"][0] += 1
            skip_reasons["log file above --max-file-mb"][1] += i.file_size
            skipped_bytes += i.file_size
            continue
        selected.append((i, kind))

    sel_bytes = sum(i.file_size for i, _ in selected)
    by_kind: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for i, kind in selected:
        by_kind[kind][0] += 1
        by_kind[kind][1] += i.file_size

    print(f"\n{'='*72}\nEXTRACTION PLAN\n{'='*72}")
    for kind, (cnt, size) in sorted(by_kind.items()):
        print(f"  KEEP  {cnt:>6} {kind:<8} files  {human(size):>12}")
    for reason, (cnt, size) in sorted(skip_reasons.items(), key=lambda kv: -kv[1][1]):
        print(f"  SKIP  {cnt:>6} files  {human(size):>12}  ({reason})")
    print(f"\n  to extract: {human(sel_bytes)}   |   skipped: {human(skipped_bytes)}")
    if oversize:
        print("\n  WARNING - these log files were skipped for being too large:")
        for i in oversize[:10]:
            print(f"    {human(i.file_size):>10}  {i.filename}")
    return selected, sel_bytes


# ----------------------------------------------------------------------
# Steps (b)-(e): stream the selected members out, one at a time
# ----------------------------------------------------------------------
def extract_selected(
    zf: zipfile.ZipFile,
    selected: List[Tuple[zipfile.ZipInfo, str]],
    out_dir: Path,
    strip_prefix: str,
) -> Dict[str, List[Path]]:
    """Copy each selected member to disk in 1 MB chunks (never all at once)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, List[Path]] = {"log": [], "label": [], "config": []}
    total_written = 0

    for n, (info, kind) in enumerate(selected, start=1):
        rel = info.filename
        if strip_prefix and rel.startswith(strip_prefix):
            rel = rel[len(strip_prefix):]
        target = out_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)

        # Re-check the disk every 200 files; cheap insurance.
        if n % 200 == 1:
            check_space(info.file_size + 64 * 1024**2, out_dir, what="continuing extraction")

        with zf.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)

        total_written += target.stat().st_size
        written[kind].append(target)
        if n % 50 == 0 or n == len(selected):
            print(f"  [{n}/{len(selected)}] {human(total_written)} written ...", flush=True)

    print(f"\n[extract] total extracted size: {human(total_written)}")
    print(f"[extract] into: {out_dir}")
    return written


def common_prefix(selected) -> str:
    """AIT zips may wrap everything in a <testbed>/ folder; strip it so the
    output is always <out>/gather, <out>/labels, <out>/processing."""
    names = [i.filename for i, _ in selected]
    tops = {n.split("/")[0] for n in names}
    if len(tops) == 1 and not any(n.split("/")[0] in ("gather", "labels", "processing") for n in names):
        return tops.pop() + "/"
    return ""


# ----------------------------------------------------------------------
# Verification: does every extracted log have a label file?
# ----------------------------------------------------------------------
def verify_labels(out_dir: Path) -> dict:
    """AIT mirrors gather/<path> as labels/<path>. Report any log file
    that has no matching label file."""
    gather = out_dir / "gather"
    labels = out_dir / "labels"
    print(f"\n{'='*72}\nVERIFICATION - log files vs label files\n{'='*72}")
    if not gather.is_dir():
        print("  no gather/ folder found - nothing to verify")
        return {"checked": 0, "matched": 0, "missing": []}

    missing: List[str] = []
    matched = 0
    checked = 0
    for log_file in sorted(p for p in gather.rglob("*") if p.is_file()):
        checked += 1
        rel = log_file.relative_to(gather)
        if (labels / rel).exists():
            matched += 1
        else:
            missing.append(str(rel))

    print(f"  log files extracted : {checked}")
    print(f"  with a label file   : {matched}")
    print(f"  without a label file: {len(missing)}")
    if missing:
        print("\n  (AIT only ships labels for files touched by the attack\n"
              "   simulation, so some of these are expected. Lines in a log\n"
              "   with no label file are treated as normal.)")
        for rel in missing[:20]:
            print(f"    - {rel}")
        if len(missing) > 20:
            print(f"    ... and {len(missing) - 20} more")
    return {"checked": checked, "matched": matched, "missing": missing}


# ----------------------------------------------------------------------
# Keep only lines inside the simulation time from dataset.yml
# ----------------------------------------------------------------------
def find_sim_times(out_dir: Path) -> Tuple[Optional[str], Optional[str], Optional[Path]]:
    """Search dataset.yml for a simulation start and end timestamp."""
    import yaml

    candidates = list(out_dir.rglob("dataset.yaml")) + list(out_dir.rglob("dataset.yml"))
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                data = yaml.safe_load(fh)
        except Exception:
            continue
        found: Dict[str, str] = {}

        def walk(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    key = str(k).lower()
                    if isinstance(v, (str, int, float)) or hasattr(v, "isoformat"):
                        if "start" in key and "start" not in found:
                            found["start"] = str(v)
                        elif ("end" in key or "stop" in key) and "end" not in found:
                            found["end"] = str(v)
                    walk(v)
            elif isinstance(obj, list):
                for v in obj:
                    walk(v)

        walk(data)
        if "start" in found or "end" in found:
            return found.get("start"), found.get("end"), path
    return None, None, (candidates[0] if candidates else None)


def trim_to_sim_time(out_dir: Path, start: Optional[str], end: Optional[str]) -> dict:
    """Drop log lines outside the simulation window and keep the label
    files in sync.

    Label files refer to lines by NUMBER, so whenever we delete a line we
    must renumber the labels too - otherwise the ground truth silently
    points at the wrong lines. Lines whose timestamp cannot be parsed are
    always kept, so an unexpected format can never throw data away.
    """
    import pandas as pd

    from src.loaders import _parse_ait_timestamp  # same parser the loader uses

    print(f"\n{'='*72}\nTRIM TO SIMULATION TIME\n{'='*72}")
    t0 = pd.to_datetime(start, errors="coerce") if start else None
    t1 = pd.to_datetime(end, errors="coerce") if end else None
    print(f"  window from dataset.yaml: {t0} .. {t1}")
    if t0 is None and t1 is None:
        print("  no usable times found - skipping the trim (nothing deleted)")
        return {"trimmed_files": 0, "lines_removed": 0, "bytes_saved": 0}

    gather = out_dir / "gather"
    labels = out_dir / "labels"
    stats = {"trimmed_files": 0, "lines_removed": 0, "lines_kept": 0, "bytes_saved": 0,
             "labels_remapped": 0, "labels_dropped": 0}

    for log_file in sorted(p for p in gather.rglob("*") if p.is_file()):
        source = _source_of(log_file.relative_to(gather).as_posix())
        size_before = log_file.stat().st_size
        keep_map: Dict[int, int] = {}   # old line number -> new line number
        new_no = 0
        tmp = Path(tempfile.mkstemp(dir=str(log_file.parent))[1])
        removed = 0
        with open(log_file, "r", encoding="utf-8", errors="replace") as src, \
             open(tmp, "w", encoding="utf-8") as dst:
            for old_no, line in enumerate(src, start=1):
                ts, _ = _parse_ait_timestamp(line.rstrip("\n"), source, 2022)
                inside = True
                if ts is not None and not pd.isna(ts):
                    if t0 is not None and ts < t0:
                        inside = False
                    if t1 is not None and ts > t1:
                        inside = False
                if inside:
                    new_no += 1
                    keep_map[old_no] = new_no
                    dst.write(line)
                else:
                    removed += 1

        if removed == 0:
            tmp.unlink()
            stats["lines_kept"] += new_no
            continue

        tmp.replace(log_file)
        stats["trimmed_files"] += 1
        stats["lines_removed"] += removed
        stats["lines_kept"] += new_no
        stats["bytes_saved"] += size_before - log_file.stat().st_size

        # Renumber the matching label file so ground truth stays correct.
        label_file = labels / log_file.relative_to(gather)
        if label_file.exists():
            kept_lines, dropped = [], 0
            with open(label_file, "r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    old = obj.get("line")
                    if old is None:
                        kept_lines.append(raw)
                        continue
                    if int(old) in keep_map:
                        obj["line"] = keep_map[int(old)]
                        kept_lines.append(json.dumps(obj))
                        stats["labels_remapped"] += 1
                    else:
                        dropped += 1
            stats["labels_dropped"] += dropped
            with open(label_file, "w", encoding="utf-8") as fh:
                for raw in kept_lines:
                    fh.write(raw + "\n")

    print(f"  files trimmed    : {stats['trimmed_files']}")
    print(f"  lines removed    : {stats['lines_removed']:,}")
    print(f"  lines kept       : {stats['lines_kept']:,}")
    print(f"  disk space saved : {human(stats['bytes_saved'])}")
    print(f"  labels renumbered: {stats['labels_remapped']:,} "
          f"(dropped with their line: {stats['labels_dropped']:,})")
    return stats


def _source_of(path: str) -> str:
    """Map a path back to one of our log source names (for timestamp parsing)."""
    return match_source(path, COMPILED_LOGS) or "syslog"


# ----------------------------------------------------------------------
def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--zip", help="path to a downloaded russellmitchell.zip")
    src_grp.add_argument("--remote", action="store_true",
                         help="stream from Zenodo without downloading the whole zip")
    ap.add_argument("--url", default=ZENODO_URL, help="archive URL for --remote")
    ap.add_argument("--out", default=None, help="output folder (default from config.yaml)")
    ap.add_argument("--list-only", action="store_true", help="print the inventory and stop")
    ap.add_argument("--no-trim", action="store_true", help="do not trim to the simulation window")
    ap.add_argument("--buffer-mb", type=float, default=1.0,
                    help="HTTP read-buffer size in MB for --remote (default 1)")
    ap.add_argument("--max-file-mb", type=float, default=200.0,
                    help="skip any single log file larger than this (default 200)")
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else Path(
        Path(__file__).resolve().parents[1], cfg["paths"]["raw"], cfg["datasets"]["ait"]["testbed_dir"]
    )

    print(f"{'='*72}\nAIT V2.0 selective extraction\n{'='*72}")
    print_disk_status(out_dir)

    zf, raw = open_archive(args)
    try:
        infos = print_inventory(zf)
        selected, sel_bytes = plan_extraction(infos, int(args.max_file_mb * 1024**2))
        if args.list_only:
            print("\n--list-only given: nothing was extracted.")
            return 0
        if not selected:
            print("\nNothing matched the selection rules - aborting.")
            return 1

        # Refuse to start if the extraction would fill the disk.
        check_space(sel_bytes, out_dir, what="AIT selective extraction")

        prefix = common_prefix(selected)
        if prefix:
            print(f"\n[extract] stripping archive prefix '{prefix}'")
        print(f"\n{'='*72}\nEXTRACTING {len(selected)} files (streamed, one at a time)\n{'='*72}")
        extract_selected(zf, selected, out_dir, prefix)
    finally:
        zf.close()
        if raw is not None:
            print(f"[remote] bytes actually downloaded: {human(raw.bytes_fetched)} "
                  f"of {human(raw.size)}")

    report = {"out_dir": str(out_dir)}
    report["verify"] = verify_labels(out_dir)

    start, end, ds_path = find_sim_times(out_dir)
    report["sim_time"] = {"start": start, "end": end,
                          "dataset_yml": str(ds_path) if ds_path else None}
    if not args.no_trim:
        report["trim"] = trim_to_sim_time(out_dir, start, end)
    else:
        print("\n--no-trim given: all log lines kept.")

    # Save the simulation window so the loader can use it as well.
    (out_dir / "extraction_report.json").write_text(json.dumps(report, indent=2, default=str))

    print(f"\n{'='*72}\nDONE\n{'='*72}")
    print(f"  extracted folder size: {human(dir_size(out_dir))}")
    print_disk_status(out_dir)
    print(f"  report written to: {out_dir / 'extraction_report.json'}")

    ok = report["verify"]["checked"] > 0
    if ok and args.zip:
        print("\nVerification passed. The zip file is no longer needed:")
        print(f"    {args.zip}  ({human(Path(args.zip).stat().st_size)})")
        print("  I will NOT delete it. Delete it yourself when you are ready:")
        print(f"    rm '{args.zip}'")
    elif not ok:
        print("\nVerification found no log files - do NOT delete the zip yet.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
