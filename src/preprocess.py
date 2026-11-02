"""Step 1 of the pipeline: mask the variable parts of a log message.

A log line is mostly boilerplate with a few values that change every time
(IP addresses, process ids, byte counts, file paths, session hashes). If we
embedded the raw text, two lines that say exactly the same thing about
different sessions would look like different events, and the number of
unique messages would explode.

Masking replaces those values with placeholders:

    "Accepted password for jhall from 192.168.10.4 port 44321 ssh2"
    -> "Accepted password for jhall from <IP> port <NUM> ssh2"

What is left is the message TEMPLATE. We embed templates, not raw lines,
which is both more meaningful and far cheaper: one embedding per unique
template instead of one per log line.

The original text is always kept alongside, so the UI can show the real
line to the analyst.
"""

from __future__ import annotations

import re
from typing import Iterable, List

import pandas as pd

# ----------------------------------------------------------------------
# Masking rules, applied IN THIS ORDER.
# Order matters: an IP address contains digits and dots, so it has to be
# replaced before the plain-number rule gets to it.
# ----------------------------------------------------------------------
MASK_RULES: List[tuple[str, re.Pattern]] = [
    # Full timestamps FIRST. An Apache date like 24/Jan/2022:03:56:53 looks
    # like an IP to the IP rule if we leave it until later.
    ("<TS>", re.compile(r"\b\d{1,2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}\b")),
    ("<TS>", re.compile(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b")),
    ("<TIME>", re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b")),
    ("<DATE>", re.compile(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b")),
    # IPv4 (optionally with a port), IPv6-ish, and MAC addresses.
    ("<IP>", re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?\b")),
    ("<IP>", re.compile(r"\b(?:[0-9A-Fa-f]{1,4}:){2,7}[0-9A-Fa-f]{1,4}\b")),
    ("<MAC>", re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")),
    # Email addresses and URLs, before paths and numbers break them up.
    ("<EMAIL>", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("<URL>", re.compile(r"\bhttps?://\S+")),
    # Absolute file paths: /var/www/site/index.php
    ("<PATH>", re.compile(r"(?<![\w<])/(?:[\w.\-+@]+/)*[\w.\-+@]+")),
    # Hex: 0x1f4a, long hex blobs, and UUIDs.
    ("<HEX>", re.compile(r"\b0[xX][0-9A-Fa-f]+\b")),
    (
        "<HEX>",
        re.compile(r"\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b"),
    ),
    ("<HEX>", re.compile(r"\b(?=[0-9A-Fa-f]*\d)(?=[0-9A-Fa-f]*[A-Fa-f])[0-9A-Fa-f]{8,}\b")),
    # Anything else that is a bare number, including negatives and decimals.
    # The lookbehind deliberately allows "_" and "-" to come first, so that
    # "blk_123" and "blk_-123" both become "blk_<NUM>" instead of being
    # treated as two different templates.
    ("<NUM>", re.compile(r"(?<![A-Za-z0-9<])[-+]?\d+(?:\.\d+)?\b")),
    # Finally squeeze repeated whitespace so templates compare cleanly.
    (" ", re.compile(r"\s+")),
]

# ----------------------------------------------------------------------
# Web request handling
# ----------------------------------------------------------------------
# In an HTTP access log the URL *is* the event. Masking the whole path to
# <PATH> turns an Nmap probe for /sdk and a normal page fetch into the
# same template, which makes a web scan invisible. So for access logs we
# keep the shape of the path and mask only its volatile parts:
#
#   /ocs/v2.php/apps/notifications/api/v1/notifications?format=json
#     -> /ocs/v2.php/apps/notifications/api/v1/notifications?<QS>
#   /user/4821/profile  ->  /user/<NUM>/profile
#
# The first few path segments carry the signal (which endpoint, which
# verb); deep dynamic ids do not.
_REQUEST_RE = re.compile(r'"(?P<verb>[A-Z]{3,7}) (?P<url>\S+) (?P<proto>HTTP/[\d.]+)"')
_QS_RE = re.compile(r"\?.*$")
_SEG_NUM_RE = re.compile(r"^[-+]?\d+$")
_SEG_HEX_RE = re.compile(r"^(?=[0-9A-Fa-f]*\d)[0-9A-Fa-f]{8,}$")
WEB_PATH_DEPTH = 4          # keep this many leading path segments verbatim


def _mask_url(url: str, depth: int = WEB_PATH_DEPTH) -> str:
    """Normalise a URL, keeping the parts that identify the endpoint."""
    url = _QS_RE.sub("?<QS>", url)
    had_qs = url.endswith("?<QS>")
    path = url[: -len("?<QS>")] if had_qs else url

    out = []
    for i, seg in enumerate(path.split("/")):
        if not seg:
            out.append(seg)
            continue
        if _SEG_NUM_RE.match(seg):
            out.append("<NUM>")
        elif _SEG_HEX_RE.match(seg):
            out.append("<HEX>")
        elif i > depth:
            out.append("<SEG>")        # deep tail: shape only
        else:
            out.append(seg)            # keep the endpoint itself
    return "/".join(out) + ("?<QS>" if had_qs else "")


def mask_web_request(text: str) -> str:
    """Mask an access-log line while preserving the requested endpoint."""
    def repl(m):
        return f'"{m.group("verb")} {_mask_url(m.group("url"))} {m.group("proto")}"'

    return _REQUEST_RE.sub(repl, text)


# Sources whose messages are HTTP requests.
WEB_SOURCES = {"apache_access"}


def mask_message(text: str, source: str | None = None) -> str:
    """Turn one raw log message into its template.

    `source` lets a log type opt into special handling. Access logs keep
    their requested endpoint instead of collapsing it to <PATH>.
    """
    if not isinstance(text, str):
        return ""
    out = text
    if source in WEB_SOURCES:
        out = mask_web_request(out)
        # The URL is already normalised; protect it from the generic
        # <PATH> and <NUM> rules below.
        # The placeholder must contain no digits, or the <NUM> rule below
        # would eat it. Letters only, wrapped in control characters that
        # cannot occur in a log line.
        protected = []
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

        def _tag(i: int) -> str:
            letters = ""
            while True:
                letters = alphabet[i % 26] + letters
                i //= 26
                if i == 0:
                    break
            return f"\x00{letters}\x01"

        def stash(m):
            protected.append(m.group(0))
            return _tag(len(protected) - 1)

        out = _REQUEST_RE.sub(stash, out)
        for placeholder, pattern in MASK_RULES:
            out = pattern.sub(placeholder, out)
        for i, original in enumerate(protected):
            out = out.replace(_tag(i), original)
        return out.strip()
    for placeholder, pattern in MASK_RULES:
        out = pattern.sub(placeholder, out)
    return out.strip()


def mask_series(messages: Iterable[str], sources: Iterable[str] | None = None) -> List[str]:
    """Mask many messages. Identical inputs are only computed once."""
    cache: dict[tuple, str] = {}
    result = []
    src_list = list(sources) if sources is not None else None
    for i, msg in enumerate(messages):
        src = src_list[i] if src_list is not None else None
        key = (msg, src)
        if key not in cache:
            cache[key] = mask_message(msg, src)
        result.append(cache[key])
    return result


def host_pattern(host: str) -> re.Pattern | None:
    """A regex matching a host name however the log spells it.

    Syslog writes the machine name into the line itself, and the spelling
    drifts: a host collected as "davey_mail" appears as "davey-mail" in
    its own logs. Separators are therefore matched loosely.
    """
    host = str(host).strip()
    if len(host) < 3 or host.lower() in {"unknown", "none", "-"}:
        return None
    parts = [re.escape(p) for p in re.split(r"[-_. ]+", host) if p]
    if not parts:
        return None
    return re.compile(r"\b" + r"[-_. ]?".join(parts) + r"\b", re.IGNORECASE)


def add_masked_column(
    df: pd.DataFrame, column: str = "message", mask_host: bool = True
) -> pd.DataFrame:
    """Add a `masked` column to a log DataFrame (keeping the original).

    If the frame has a `host` column, that machine's own name is replaced
    by <HOST> first. This matters a great deal for the spread check: the
    hostname is a variable part of the line, exactly like an IP address,
    and it is already recorded in the `host` column. Leaving it inside the
    text would make the SAME event on two machines look like two different
    templates, so no change could ever appear "fleet-wide".
    """
    out = df.copy()
    if mask_host and "host" in out.columns:
        masked_text = out[column].astype(str).copy()
        for host, group in out.groupby("host", sort=False):
            pattern = host_pattern(host)
            if pattern is None:
                continue
            masked_text.loc[group.index] = [
                pattern.sub("<HOST>", m) for m in masked_text.loc[group.index]
            ]
        srcs = out["source"].tolist() if "source" in out.columns else None
        out["masked"] = mask_series(masked_text.tolist(), srcs)
    else:
        srcs = out["source"].tolist() if "source" in out.columns else None
        out["masked"] = mask_series(out[column].tolist(), srcs)
    return out


def template_stats(df: pd.DataFrame) -> dict:
    """How much masking compressed the data - shown in the UI."""
    raw_unique = int(df["message"].nunique())
    masked_unique = int(df["masked"].nunique())
    return {
        "lines": int(len(df)),
        "unique_raw_messages": raw_unique,
        "unique_templates": masked_unique,
        "compression": (raw_unique / masked_unique) if masked_unique else float("nan"),
        "embeddings_saved": raw_unique - masked_unique,
    }
