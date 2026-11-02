"""Unified log loaders for the three datasets used in the paper.

Every loader returns ONE pandas DataFrame with the same schema:

    timestamp  : datetime64  - when the line was written
    host       : str         - machine the line came from
    host_type  : str         - machine role (web server, compute node, ...)
    source     : str         - which log file (auth, syslog, apache_access, ...)
    message    : str         - the free-text part of the line
    label      : int         - 1 = attack / anomalous, 0 = normal, -1 = unknown
    dataset    : str         - "bgl" | "hdfs" | "ait"

Extra helper columns (not part of the required schema but useful later):

    group_key  : str         - what to group by when building sequences
                               (host for BGL/AIT, block id for HDFS)
    line_no    : int         - original line number in the source file
    raw        : str         - the untouched original line
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from .utils import derive_host_type, load_config, project_path

# The canonical column order of every loader's output.
SCHEMA = [
    "timestamp",
    "host",
    "host_type",
    "source",
    "message",
    "label",
    "dataset",
    "group_key",
    "line_no",
    "raw",
]


# ----------------------------------------------------------------------
# BGL  (Loghub)
# ----------------------------------------------------------------------
# Example line:
# - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 \
#   R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
# R02-M1-N0-C:J12-U11 -> midplane "R02-M1"
BGL_MIDPLANE_RE = re.compile(r"^(R\d+-M\d+)")

BGL_RE = re.compile(
    r"^(?P<label>\S+)\s+(?P<epoch>\d+)\s+(?P<date>\S+)\s+(?P<node>\S+)\s+"
    r"(?P<time>\S+)\s+(?P<node2>\S+)\s+(?P<type>\S+)\s+(?P<component>\S+)\s+"
    r"(?P<level>\S+)\s+(?P<content>.*)$"
)


def load_bgl(cfg: dict, max_lines: Optional[int] = None) -> pd.DataFrame:
    """Load the BGL log. The node column is a real machine id, so the
    spread check of our defense can be evaluated on this dataset."""
    ds = cfg["datasets"]["bgl"]
    path = project_path(cfg["paths"]["raw"], ds["log_file"])
    granularity = ds.get("host_granularity", "node")
    rows: List[dict] = []

    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if max_lines is not None and len(rows) >= max_lines:
                break
            line = line.rstrip("\n")
            m = BGL_RE.match(line)
            if not m:
                continue  # a handful of malformed lines are simply skipped
            g = m.groupdict()
            # BGL convention: a "-" in the first column means NORMAL,
            # anything else is an alert category (= anomalous).
            label = 0 if g["label"] == "-" else 1
            node = g["node"]

            # One "machine" is either the node itself or the midplane board
            # it sits on (see host_granularity in config.yaml).
            if granularity == "midplane":
                m_mid = BGL_MIDPLANE_RE.match(node)
                if m_mid:
                    host = m_mid.group(1)
                    host_type = ds.get("midplane_host_type", "compute_midplane")
                else:
                    # BGL uses placeholders like "NULL" and
                    # "UNKNOWN_LOCATION" when it does not know the node.
                    # These are not machines, so they get their own host
                    # type and never dilute the spread calculation.
                    host = node
                    host_type = ds.get("unknown_host_type", "unknown_host")
            else:
                host = node
                host_type = derive_host_type(
                    node, ds.get("host_type_rules"), ds.get("default_host_type", "other")
                )
            rows.append(
                {
                    "timestamp": pd.to_datetime(int(g["epoch"]), unit="s"),
                    "host": host,
                    "host_type": host_type,
                    # Component gives a natural "log source" for BGL.
                    "source": f"{g['type']}_{g['component']}".lower(),
                    "message": g["content"].strip(),
                    "label": label,
                    "dataset": "bgl",
                    "group_key": host,
                    "line_no": i + 1,
                    "raw": line,
                    "node": node,   # keep the real node id for reference
                }
            )

    return _finalize(rows)


# ----------------------------------------------------------------------
# HDFS  (Loghub)
# ----------------------------------------------------------------------
# Example line:
# 081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 ...
HDFS_RE = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{1,6})\s+(?P<pid>\d+)\s+(?P<level>\w+)\s+"
    r"(?P<component>\S+?):\s+(?P<content>.*)$"
)
BLOCK_RE = re.compile(r"blk_-?\d+")


def load_hdfs(cfg: dict, max_lines: Optional[int] = None) -> pd.DataFrame:
    """Load the HDFS log.

    HDFS has no machine/host column, so the spread check CANNOT be used
    here (`spread_supported: false` in config.yaml). HDFS is only used
    for a detection-accuracy comparison. Labels are per block id and
    come from anomaly_label.csv; every line of a block inherits the
    block's label.
    """
    ds = cfg["datasets"]["hdfs"]
    path = project_path(cfg["paths"]["raw"], ds["log_file"])

    # Block id -> label, read once into a dict.
    label_map: Dict[str, int] = {}
    label_path = project_path(cfg["paths"]["raw"], ds.get("label_file", ""))
    if ds.get("label_file") and label_path.exists():
        lab = pd.read_csv(label_path)
        label_map = {
            str(b): (1 if str(l).strip().lower() == "anomaly" else 0)
            for b, l in zip(lab["BlockId"], lab["Label"])
        }

    rows: List[dict] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if max_lines is not None and len(rows) >= max_lines:
                break
            line = line.rstrip("\n")
            m = HDFS_RE.match(line)
            if not m:
                continue
            g = m.groupdict()
            # "081109" + "203615"  ->  2008-11-09 20:36:15
            ts = pd.to_datetime(g["date"] + g["time"].zfill(6), format="%y%m%d%H%M%S")

            blocks = BLOCK_RE.findall(g["content"])
            block_id = blocks[0] if blocks else ""
            if not label_map:
                label = -1  # labels not downloaded -> unknown
            elif block_id:
                label = label_map.get(block_id, -1)
            else:
                label = 0  # lines without a block id are background chatter

            rows.append(
                {
                    "timestamp": ts,
                    "host": "unknown",       # HDFS really has no host field
                    "host_type": "unknown",
                    "source": g["component"],
                    "message": g["content"].strip(),
                    "label": label,
                    "dataset": "hdfs",
                    # Sequences are grouped per block, the standard HDFS setup.
                    "group_key": block_id or f"nohost_{g['pid']}",
                    "line_no": i + 1,
                    "raw": line,
                }
            )

    df = _finalize(rows)
    df["block_id"] = df["message"].str.extract(f"({BLOCK_RE.pattern})", expand=False).fillna("")
    return df


# ----------------------------------------------------------------------
# AIT Log Data Set V2.0
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# Timestamp formats that appear inside a single AIT testbed.
# Each log type writes the time differently, so we try them in order and
# keep the first one that parses. A line whose time cannot be read is
# counted and reported (never silently dropped without a warning).
# ----------------------------------------------------------------------
# "Jan 21 10:00:00 host service[pid]: msg"      - auth.log, syslog, mail, dnsmasq
SYSLOG_RE = re.compile(
    r"^(?P<mon>[A-Z][a-z]{2})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})\s+(?P<rest>.*)$"
)
# "2022-01-21 00:09:11 msg"                     - openvpn.log
ISO_RE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})\s*(?P<rest>.*)$")
# "type=USER_ACCT msg=audit(1642723741.072:375): ..."  - auditd
AUDIT_RE = re.compile(r"msg=audit\((?P<epoch>\d+(?:\.\d+)?):\d+\)")
# '... [21/Jan/2022:10:00:00 +0000] "GET / HTTP/1.1" 200'  - Apache access
APACHE_ACCESS_RE = re.compile(r"\[(?P<ts>\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2})")
# "[Fri Jan 21 10:00:00.123456 2022] [php:error] ..."     - Apache error
APACHE_ERROR_RE = re.compile(
    r"^\[(?P<ts>[A-Za-z]{3} [A-Za-z]{3} +\d{1,2} \d{2}:\d{2}:\d{2})(?:\.\d+)? (?P<year>\d{4})\]"
)


def _try_syslog(line, year):
    m = SYSLOG_RE.match(line)
    if not m:
        return None
    ts = pd.to_datetime(
        f"{year} {m.group('mon')} {m.group('day')} {m.group('time')}",
        format="%Y %b %d %H:%M:%S",
        errors="coerce",
    )
    return None if pd.isna(ts) else (ts, m.group("rest"))


def _try_iso(line, year):
    m = ISO_RE.match(line)
    if not m:
        return None
    ts = pd.to_datetime(m.group("ts"), errors="coerce")
    return None if pd.isna(ts) else (ts, m.group("rest"))


def _try_audit(line, year):
    m = AUDIT_RE.search(line)
    if not m:
        return None
    ts = pd.to_datetime(float(m.group("epoch")), unit="s", errors="coerce")
    # An audit line has no separate "message" part - keep the whole line.
    return None if pd.isna(ts) else (ts, line)


def _try_apache_access(line, year):
    m = APACHE_ACCESS_RE.search(line)
    if not m:
        return None
    ts = pd.to_datetime(m.group("ts"), format="%d/%b/%Y:%H:%M:%S", errors="coerce")
    return None if pd.isna(ts) else (ts, line)


def _try_apache_error(line, year):
    m = APACHE_ERROR_RE.match(line)
    if not m:
        return None
    ts = pd.to_datetime(
        f"{m.group('ts')} {m.group('year')}", format="%a %b %d %H:%M:%S %Y", errors="coerce"
    )
    return None if pd.isna(ts) else (ts, line[m.end():].strip())


# Which parser to try first for each log source; the rest are tried after,
# so an unexpected format in a known file still gets parsed.
_PARSERS = {
    "apache_access": [_try_apache_access],
    "apache_error": [_try_apache_error],
    "audit": [_try_audit],
    "openvpn": [_try_iso],
}
_ALL_PARSERS = [_try_syslog, _try_iso, _try_audit, _try_apache_access, _try_apache_error]


def _parse_ait_timestamp(line: str, source: str, default_year: int):
    """Pull a timestamp out of one AIT log line.

    Returns (timestamp, message); timestamp is pd.NaT if nothing matched.
    """
    for parser in _PARSERS.get(source, []) + _ALL_PARSERS:
        out = parser(line, default_year)
        if out is not None:
            return out
    return pd.NaT, line


def _ait_label_lines(label_path: Path) -> set[int]:
    """Read an AIT label file and return the set of attack line numbers.

    AIT V2 label files hold one JSON object per line, e.g.
        {"line": 1234, "labels": ["attacker_change_user"], "rules": {...}}
    Any labelled line counts as attack-related for our purposes.
    """
    attack_lines: set[int] = set()
    if not label_path.exists():
        return attack_lines
    with open(label_path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            line_no = obj.get("line")
            labels = obj.get("labels") or []
            if line_no is not None and labels:
                attack_lines.add(int(line_no))
    return attack_lines


def compile_log_sources(log_sources: Dict[str, Iterable[str]]) -> Dict[str, list]:
    """Pre-compile the log-source regexes from config.yaml."""
    return {src: [re.compile(p) for p in pats] for src, pats in log_sources.items()}


def match_source(path: str, compiled: Dict[str, list]) -> Optional[str]:
    """Decide which configured log source a path belongs to (or None).

    The same function is used by scripts/extract_ait.py, so the archive
    and the loader always agree on what counts as an auth log, a syslog
    and so on.
    """
    low = str(path).lower()
    for source, regexes in compiled.items():
        if any(r.search(low) for r in regexes):
            return source
    return None


def load_ait(cfg: dict, max_lines: Optional[int] = None) -> pd.DataFrame:
    """Load one AIT testbed: all hosts, the configured log sources, and
    the per-line attack labels that ship with the dataset."""
    ds = cfg["datasets"]["ait"]
    testbed = project_path(cfg["paths"]["raw"], ds["testbed_dir"])
    if not testbed.exists():
        raise FileNotFoundError(
            f"AIT testbed not found at {testbed}. See README.md for the download steps."
        )

    # AIT ships the logs under <testbed>/gather/<host>/... and the labels
    # under <testbed>/labels/<host>/... with identical sub-paths.
    gather_dir = testbed / "gather" if (testbed / "gather").is_dir() else testbed
    labels_dir = testbed / "labels"
    default_year = int(ds.get("default_year", 2022))
    compiled_sources = compile_log_sources(ds["log_sources"])

    rows: List[dict] = []
    unparsed: Dict[str, int] = {}   # source -> lines whose time we could not read
    for host_dir in sorted(p for p in gather_dir.iterdir() if p.is_dir()):
        host = host_dir.name
        host_type = derive_host_type(
            host, ds.get("host_type_rules"), ds.get("default_host_type", "other")
        )
        for file_path in sorted(host_dir.rglob("*")):
            if not file_path.is_file():
                continue
            source = match_source(file_path.relative_to(gather_dir).as_posix(), compiled_sources)
            if source is None:
                continue

            rel = file_path.relative_to(gather_dir)
            attack_lines = _ait_label_lines(labels_dir / rel) if labels_dir.is_dir() else set()

            with open(file_path, "r", encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh, start=1):
                    if max_lines is not None and len(rows) >= max_lines:
                        break
                    line = line.rstrip("\n")
                    if not line.strip():
                        continue
                    ts, msg = _parse_ait_timestamp(line, source, default_year)
                    if ts is pd.NaT or pd.isna(ts):
                        unparsed[source] = unparsed.get(source, 0) + 1
                    rows.append(
                        {
                            "timestamp": ts,
                            "host": host,
                            "host_type": host_type,
                            "source": source,
                            "message": msg.strip(),
                            "label": 1 if i in attack_lines else 0,
                            "dataset": "ait",
                            "group_key": f"{host}|{source}",
                            "line_no": i,
                            "raw": line,
                        }
                    )

    if unparsed:
        total = sum(unparsed.values())
        print(
            f"[loaders] WARNING: {total} AIT lines had no readable timestamp "
            f"and were dropped: {unparsed}"
        )
    df = _finalize(rows)
    df.attrs["unparsed_timestamps"] = unparsed
    return df


# ----------------------------------------------------------------------
# Shared tail end of every loader
# ----------------------------------------------------------------------
def _finalize(rows: List[dict]) -> pd.DataFrame:
    """Turn the collected rows into a clean, time-sorted DataFrame."""
    if not rows:
        return pd.DataFrame(columns=SCHEMA)
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    # Keep the canonical columns first, then anything extra a loader added.
    extra = [c for c in df.columns if c not in SCHEMA]
    return df[SCHEMA + extra]


LOADERS = {"bgl": load_bgl, "hdfs": load_hdfs, "ait": load_ait}


# ----------------------------------------------------------------------
# Parquet cache
# ----------------------------------------------------------------------
# Parsing AIT from text takes about half a minute; reading it back from
# Parquet takes well under a second, and Parquet is compressed, so it
# also costs far less disk than CSV would.
def _cache_key(name: str, cfg: dict, max_lines: Optional[int]) -> str:
    """A short fingerprint of everything that changes the parsed output."""
    ds_cfg = json.dumps(cfg["datasets"][name], sort_keys=True, default=str)
    digest = hashlib.sha1(ds_cfg.encode()).hexdigest()[:8]
    rows = "all" if max_lines is None else str(max_lines)
    return f"{name}_{rows}_{digest}"


def load_dataset(
    name: str,
    cfg: Optional[dict] = None,
    demo_mode: Optional[bool] = None,
    use_cache: bool = True,
    rebuild: bool = False,
) -> pd.DataFrame:
    """Load any dataset by name: load_dataset("bgl").

    demo_mode=None follows config.yaml; True/False overrides it.
    In demo mode only the first `demo_max_lines` rows are kept.

    The parsed DataFrame is cached as compressed Parquet under
    data/processed/. The cache key includes the dataset's config, so
    editing config.yaml automatically invalidates it. Pass rebuild=True
    to force a re-parse.
    """
    cfg = cfg or load_config()
    name = name.lower()
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {sorted(LOADERS)}.")
    demo = cfg.get("demo_mode", False) if demo_mode is None else demo_mode
    demo_cfg = cfg.get("demo", {}) or {}

    # AIT is sliced by TIME (so every host stays in the sample); the
    # single-file datasets are simply cut off after N lines.
    ait_window = None
    if demo and name == "ait":
        ait_window = (demo_cfg.get("ait_start"), demo_cfg.get("ait_end"))
        max_lines = None          # parse everything, then slice
    else:
        max_lines = int(demo_cfg.get("max_lines", 2000)) if demo else None

    cache_file = project_path(
        cfg["paths"]["processed"], f"{_cache_key(name, cfg, max_lines)}.parquet"
    )
    if use_cache and not rebuild and cache_file.exists():
        df = pd.read_parquet(cache_file)
    else:
        df = LOADERS[name](cfg, max_lines=max_lines)
        if use_cache and not df.empty:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            # Snappy-compressed Parquet: small on disk, fast to read back.
            df.to_parquet(cache_file, index=False, compression="snappy")

    if ait_window is not None:
        df = slice_time_window(df, *ait_window)
    return df


def slice_time_window(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Keep only the rows inside [start, end]; either bound may be None."""
    out = df
    if start is not None:
        out = out[out["timestamp"] >= pd.to_datetime(start)]
    if end is not None:
        out = out[out["timestamp"] <= pd.to_datetime(end)]
    return out.reset_index(drop=True)


def dataset_info(name: str, cfg: Optional[dict] = None) -> dict:
    """Static facts about a dataset that the UI needs to know."""
    cfg = cfg or load_config()
    ds = cfg["datasets"][name.lower()]
    return {
        "name": name.lower(),
        "spread_supported": bool(ds.get("spread_supported", False)),
        "config": ds,
    }


def summarize(df: pd.DataFrame) -> dict:
    """Numbers shown on the Data Explorer page. Nothing is hard-coded."""
    if df.empty:
        return {"lines": 0}
    labelled = df[df["label"] >= 0]
    return {
        "lines": int(len(df)),
        "hosts": int(df["host"].nunique()),
        "host_types": int(df["host_type"].nunique()),
        "sources": int(df["source"].nunique()),
        "time_start": df["timestamp"].min(),
        "time_end": df["timestamp"].max(),
        "attack_lines": int((df["label"] == 1).sum()),
        "attack_pct": (
            float((labelled["label"] == 1).mean() * 100) if len(labelled) else float("nan")
        ),
        "unlabelled_lines": int((df["label"] < 0).sum()),
    }
