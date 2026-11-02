"""Step 4 and 6: simulating a benign update and a disguised attack.

No public log dataset contains a labelled software update, and none
contains an attacker who deliberately disguises their activity as one.
So we create both, on top of real logs, and keep exact ground truth for
each modified or injected line.

(a) Drift simulator - a BENIGN software update
    From a chosen time, the logs of a chosen fraction of hosts OF ONE
    HOST TYPE start being written differently. This is what a real
    rollout looks like: it hits most machines of a type at once.

(b) Disguised attack simulator - the POISONING attack
    Malicious lines are rewritten to reuse the words and structure of the
    normal logs already on the target hosts, and repeated steadily over
    time. They are persistent and they look similar to normal - the two
    signals a naive adaptive detector trusts. The one thing the attacker
    cannot fake is SPREAD: a foothold on one or two machines cannot
    produce a fleet-wide change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# (a) Benign drift
# ----------------------------------------------------------------------
# A software update usually renames things rather than changing meaning.
# Applied in order, case-insensitively, preserving the rest of the line.
SYNONYM_RULES: List[tuple[str, str]] = [
    (r"\bConnection closed\b", "Session terminated"),
    (r"\bConnection reset\b", "Session reset"),
    (r"\bAccepted password\b", "Credential accepted"),
    (r"\bFailed password\b", "Credential rejected"),
    (r"\bsession opened\b", "session established"),
    (r"\bsession closed\b", "session ended"),
    (r"\bStarted\b", "Launched"),
    (r"\bStopped\b", "Halted"),
    (r"\bStarting\b", "Launching"),
    (r"\bquery\b", "lookup"),
    (r"\bforwarded\b", "relayed"),
    (r"\breply\b", "response"),
    (r"\berror\b", "failure"),
    (r"\bwarning\b", "notice"),
    (r"\bfailed\b", "unsuccessful"),
    (r"\bcache\b", "buffer"),
    (r"\binterrupt\b", "signal"),
    (r"\bauthentication\b", "authn"),
    (r"\buser\b", "principal"),
    (r"\bdaemon\b", "service"),
]
_COMPILED_SYNONYMS = [(re.compile(p, re.IGNORECASE), r) for p, r in SYNONYM_RULES]

_KV_RE = re.compile(r"\b[\w.-]+=[^\s,;]+")


def reword(message: str, rng: np.random.Generator) -> str:
    """Rename things the way a new software version would."""
    out = message
    for pattern, replacement in _COMPILED_SYNONYMS:
        out = pattern.sub(replacement, out)
    return out


def add_extra_field(message: str, rng: np.random.Generator) -> str:
    """A new version that logs one extra measurement per line."""
    field = rng.choice(["bytes_sent", "duration_ms", "req_id", "tls_version"])
    if field == "tls_version":
        return f"{message}, tls_version={rng.choice(['1.2', '1.3'])}"
    return f"{message}, {field}={int(rng.integers(10, 999999))}"


def reorder_fields(message: str, rng: np.random.Generator) -> str:
    """A new version that prints the same key=value pairs in another order."""
    pairs = _KV_RE.findall(message)
    if len(pairs) >= 2:
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        out = message
        # Replace each original pair, left to right, with the shuffled one.
        for original, new in zip(pairs, shuffled):
            out = out.replace(original, "\x00" + new, 1)
        return out.replace("\x00", "")
    # No key=value pairs: swap the first two words instead.
    words = message.split()
    if len(words) >= 3:
        words[0], words[1] = words[1], words[0]
        return " ".join(words)
    return message


DRIFT_FUNCTIONS = {"reword": reword, "extra_field": add_extra_field, "reorder": reorder_fields}


def time_at_fraction(df: pd.DataFrame, fraction: float) -> pd.Timestamp:
    """The timestamp `fraction` of the way through the timeline."""
    times = pd.to_datetime(df["timestamp"])
    return times.min() + (times.max() - times.min()) * float(fraction)


def pick_hosts(
    df: pd.DataFrame, host_type: str, fraction: float, rng: np.random.Generator
) -> List[str]:
    """Choose which hosts of a type receive the update."""
    hosts = sorted(df.loc[df["host_type"] == host_type, "host"].unique())
    if not hosts:
        return []
    n = max(1, int(round(len(hosts) * float(fraction))))
    return sorted(rng.choice(hosts, size=min(n, len(hosts)), replace=False).tolist())


@dataclass
class DriftResult:
    df: pd.DataFrame
    hosts: List[str]
    start_time: pd.Timestamp
    drift_type: str
    n_modified: int
    all_hosts_of_type: int

    def summary(self) -> dict:
        return {
            "drift_type": self.drift_type,
            "start_time": self.start_time,
            "hosts_updated": len(self.hosts),
            "hosts_of_type": self.all_hosts_of_type,
            "host_coverage": (len(self.hosts) / self.all_hosts_of_type)
            if self.all_hosts_of_type
            else 0.0,
            "lines_modified": self.n_modified,
        }


def simulate_drift(
    df: pd.DataFrame,
    host_type: str,
    host_fraction: float = 0.9,
    start_fraction: float = 0.5,
    drift_type: str = "reword",
    start_time: Optional[pd.Timestamp] = None,
    seed: int = 42,
) -> DriftResult:
    """Apply a benign "software update" to most hosts of one host type."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    if "is_drifted" not in out.columns:
        out["is_drifted"] = False
    if "message_original" not in out.columns:
        out["message_original"] = out["message"]

    if drift_type not in DRIFT_FUNCTIONS:
        raise ValueError(f"unknown drift type {drift_type!r}; choose from {list(DRIFT_FUNCTIONS)}")
    transform = DRIFT_FUNCTIONS[drift_type]

    start = pd.to_datetime(start_time) if start_time is not None else time_at_fraction(out, start_fraction)
    hosts = pick_hosts(out, host_type, host_fraction, rng)
    all_of_type = int(out.loc[out["host_type"] == host_type, "host"].nunique())

    mask = out["host"].isin(hosts) & (pd.to_datetime(out["timestamp"]) >= start)
    if mask.any():
        out.loc[mask, "message"] = [transform(m, rng) for m in out.loc[mask, "message"]]
        out.loc[mask, "is_drifted"] = True

    return DriftResult(out, hosts, start, drift_type, int(mask.sum()), all_of_type)


# ----------------------------------------------------------------------
# (b) Disguised attack
# ----------------------------------------------------------------------
# Tokens that make a line genuinely malicious. They are inserted INTO a
# normal-looking line, which is what makes the attack "disguised".
ATTACK_TOKENS = [
    "cmd=/bin/sh",
    "cmd=/usr/bin/whoami",
    "exec=/tmp/.svc-update",
    "shell=/bin/bash -i",
    "payload=base64",
    "tunnel=established",
]
ATTACK_PRINCIPALS = ["svc_update", "sys_admin", "backup_op", "root"]


@dataclass
class AttackResult:
    df: pd.DataFrame
    hosts: List[str]
    start_time: pd.Timestamp
    n_injected: int
    all_hosts_of_type: int
    examples: List[tuple[str, str]]       # (donor normal line, disguised line)

    def summary(self) -> dict:
        return {
            "start_time": self.start_time,
            "attacked_hosts": len(self.hosts),
            "hosts_of_type": self.all_hosts_of_type,
            "host_coverage": (len(self.hosts) / self.all_hosts_of_type)
            if self.all_hosts_of_type
            else 0.0,
            "lines_injected": self.n_injected,
        }


def disguise(normal_message: str, rng: np.random.Generator, retain: float = 0.95) -> str:
    """Rewrite a malicious event using the words of a normal log line.

    `retain` is the attacker's stealth dial: the fraction of the donor
    message kept before attacker content takes over. It trades the
    attacker's two competing needs against each other.

      retain -> 1.0  Almost the donor line. Passes any similarity check,
                     but is so unremarkable that the detector never
                     flagged it: there is nothing to absorb.
      retain -> 0.0  Mostly attacker content. Reliably detected, but far
                     enough from normal that a similarity check refuses
                     to adapt to it.

    The interesting regime is in between. Sweeping `retain` is how we map
    where adaptation-time poisoning actually works.
    """
    words = normal_message.split()
    keep = max(1, int(round(len(words) * float(np.clip(retain, 0.05, 1.0)))))
    head = " ".join(words[:keep])

    # Swap in an attacker-controlled principal where the donor names one.
    principal = str(rng.choice(ATTACK_PRINCIPALS))
    head = re.sub(r"\bfor\s+(\w+)\b", f"for {principal}", head, count=1)
    head = re.sub(r"\buser=(\S+)", f"user={principal}", head, count=1)

    # Attacker content fills the space the donor no longer occupies, so a
    # less stealthy line is both shorter on donor text and longer on
    # attacker text.
    dropped = len(words) - keep
    n_tokens = int(np.clip(1 + dropped // 3, 1, len(ATTACK_TOKENS)))
    tokens = list(rng.choice(ATTACK_TOKENS, size=n_tokens, replace=False))
    return " ".join([head] + tokens)


def simulate_disguised_attack(
    df: pd.DataFrame,
    host_type: str,
    n_hosts: int = 2,
    start_fraction: float = 0.6,
    repeat_every_minutes: float = 5.0,
    start_time: Optional[pd.Timestamp] = None,
    donor_pool: int = 25,
    n_variants: int = 3,
    retain: float = 0.95,
    seed: int = 42,
) -> AttackResult:
    """Inject a persistent, normal-looking attack on a FEW hosts only."""
    rng = np.random.default_rng(seed + 1)
    out = df.copy()
    for col, default in [("is_injected", False), ("is_drifted", False)]:
        if col not in out.columns:
            out[col] = default
    if "message_original" not in out.columns:
        out["message_original"] = out["message"]

    start = pd.to_datetime(start_time) if start_time is not None else time_at_fraction(out, start_fraction)
    end = pd.to_datetime(out["timestamp"]).max()

    of_type = out[out["host_type"] == host_type]
    all_of_type = int(of_type["host"].nunique())
    if all_of_type == 0:
        return AttackResult(out, [], start, 0, 0, [])

    # Attack the busiest hosts of the type - a realistic foothold.
    busiest = of_type.groupby("host").size().sort_values(ascending=False)
    hosts = sorted(busiest.index[: max(1, int(n_hosts))].tolist())

    # Donor lines: the most common NORMAL messages already on those hosts
    # before the attack starts. Reusing them is the disguise.
    history = out[
        out["host"].isin(hosts)
        & (pd.to_datetime(out["timestamp"]) < start)
        & (out["label"] != 1)
    ]
    if history.empty:
        history = out[out["host"].isin(hosts) & (out["label"] != 1)]
    if history.empty:
        return AttackResult(out, hosts, start, 0, all_of_type, [])

    donors = history["message"].value_counts().head(donor_pool)
    donor_messages = donors.index.tolist()
    donor_rows = {m: history[history["message"] == m].iloc[0] for m in donor_messages}

    # Persistent: one burst every `repeat_every_minutes` until the end.
    step = pd.Timedelta(minutes=float(repeat_every_minutes))
    times = []
    t = start
    while t <= end:
        times.append(t)
        t = t + step

    # A real attacker repeats the SAME few disguised messages, which is
    # what makes the change look persistent and learnable. Randomising
    # every line instead would keep producing brand-new templates and no
    # detector could ever settle on them.
    variants = []
    for i in range(max(1, int(n_variants))):
        donor_msg = str(donor_messages[i % len(donor_messages)])
        variants.append((donor_msg, disguise(donor_msg, rng, retain=retain)))
    examples = list(variants[:5])

    new_rows = []
    for step_no, t in enumerate(times):
        for host in hosts:
            donor_msg, disguised = variants[step_no % len(variants)]
            template_row = donor_rows[donor_msg]
            row = template_row.to_dict()
            row.update(
                {
                    "timestamp": t,
                    "host": host,
                    "host_type": host_type,
                    "message": disguised,
                    "message_original": disguised,
                    "label": 1,
                    "is_injected": True,
                    "is_drifted": False,
                    # group_key is inherited from the donor row: the attack
                    # appears inside a stream that already exists on that host.
                    "raw": disguised,
                }
            )
            new_rows.append(row)

    if not new_rows:
        return AttackResult(out, hosts, start, 0, all_of_type, examples)

    injected = pd.DataFrame(new_rows)[out.columns]
    combined = (
        pd.concat([out, injected], ignore_index=True)
        .sort_values("timestamp", kind="stable")
        .reset_index(drop=True)
    )
    return AttackResult(combined, hosts, start, len(injected), all_of_type, examples)


# ----------------------------------------------------------------------
def best_spread_host_type(df: pd.DataFrame, min_hosts: int = 2) -> Optional[str]:
    """The host type with the most hosts - the best place to show spread."""
    counts = df.groupby("host_type")["host"].nunique().sort_values(ascending=False)
    counts = counts[counts >= min_hosts]
    return str(counts.index[0]) if len(counts) else None
