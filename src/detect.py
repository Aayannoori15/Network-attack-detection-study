"""The detector we actually recommend, in one small file.

Eight measurements of a log line's text SHAPE, compared against what was
normal during training. No template masking, no sentence embeddings, no
neural network, no training step. On the AIT testbed this scores the
highest F1 and the highest ROC-AUC of every model tried, resists
poisoning best, and runs in about five seconds end to end.

    from src.detect import ShapeDetector
    d = ShapeDetector().fit(normal_training_lines)
    scores = d.score(new_lines)
    alarms = scores > d.threshold

Why it works: the attack in this data hides stolen bytes inside DNS
sub-domains, which makes those lines four times longer and far more
jumbled than any real query. A sentence embedding deliberately throws
that away - it captures what a line *means*, and both lines still mean
"a DNS lookup". Measuring the shape keeps exactly the signal the
embedding discards.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

FEATURES = ["length", "entropy", "max_token_len", "mean_token_len",
            "digit_ratio", "upper_ratio", "special_ratio", "n_tokens"]

FEATURE_LABELS = {
    "length": "characters in the line",
    "entropy": "how jumbled the characters are",
    "max_token_len": "longest word",
    "mean_token_len": "average word length",
    "digit_ratio": "share that is digits",
    "upper_ratio": "share that is capitals",
    "special_ratio": "share that is punctuation",
    "n_tokens": "number of words",
}

_TOKEN_SPLIT = re.compile(r"[\s./:=,_\-]+")


def _entropy(text: str) -> float:
    """Shannon entropy of the characters, in bits."""
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


def measure(messages: Sequence[str]) -> np.ndarray:
    """Turn raw log lines into an (n, 8) matrix of shape measurements.

    Each distinct message is measured once and reused - log files repeat
    themselves constantly, so this is most of the speed.
    """
    cache: dict[str, np.ndarray] = {}
    out = np.zeros((len(messages), len(FEATURES)), dtype=np.float32)
    for i, msg in enumerate(messages):
        text = msg if isinstance(msg, str) else ""
        hit = cache.get(text)
        if hit is None:
            n = max(len(text), 1)
            tokens = [t for t in _TOKEN_SPLIT.split(text) if t]
            lengths = [len(t) for t in tokens] or [0]
            hit = np.array([
                len(text),
                _entropy(text),
                max(lengths),
                float(np.mean(lengths)),
                sum(ch.isdigit() for ch in text) / n,
                sum(ch.isupper() for ch in text) / n,
                sum(not ch.isalnum() and not ch.isspace() for ch in text) / n,
                len(tokens),
            ], dtype=np.float32)
            cache[text] = hit
        out[i] = hit
    return out


@dataclass
class Explanation:
    """Why one line scored what it did - for showing an analyst."""

    message: str
    score: float
    threshold: float
    per_feature: list          # (name, value, median, iqr, deviation)
    worst_feature: str

    @property
    def alarm(self) -> bool:
        return self.score > self.threshold


class ShapeDetector:
    """Flags log lines whose text shape is unlike normal traffic."""

    # A measurement's scale is never allowed below this fraction of its
    # own median, nor below MIN_SCALE in absolute terms.
    MIN_SCALE_FRACTION = 0.05
    MIN_SCALE = 1e-3
    # No single measurement may contribute more than this many IQRs, so a
    # near-constant feature cannot dominate the other seven.
    MAX_DEVIATION = 50.0

    def __init__(self, alert_fraction: float = 0.20):
        # "Alarm on the most unusual X% of normal traffic." Chosen on a
        # validation slice, never on the data being reported.
        self.alert_fraction = float(alert_fraction)
        self.median: np.ndarray | None = None
        self.iqr: np.ndarray | None = None
        self.threshold: float = 0.0

    # -- learning ---------------------------------------------------
    def fit(self, normal_messages: Sequence[str]) -> "ShapeDetector":
        """Learn normal from training lines. There is no model to train.

        We use the MEDIAN and the INTERQUARTILE RANGE, not the mean and
        standard deviation. A mean is dragged upward by a handful of
        extreme lines, which is exactly what an attacker supplies; a
        median cannot be moved without supplying more than half the data.
        That one choice is why this detector survives poisoning.
        """
        X = measure(list(normal_messages))
        self.median = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr = q75 - q25

        # A measurement can be perfectly constant in training - a log
        # source where every line has the same word count, say. Its IQR
        # is then 0, and dividing by a tiny floor turns any difference at
        # all into an enormous score, so that one degenerate measurement
        # drowns out the other seven. We therefore floor the scale
        # relative to the measurement's own size, and cap how much any
        # single measurement may contribute.
        floor = np.maximum(np.abs(self.median) * self.MIN_SCALE_FRACTION,
                           self.MIN_SCALE)
        self.iqr = np.maximum(iqr, floor)
        self.threshold = self._pick_threshold(self.score(normal_messages))
        return self

    def _pick_threshold(self, train_scores: np.ndarray) -> float:
        """The cut-off that alarms on `alert_fraction` of normal traffic.

        Not simply a percentile of the scores: log files repeat the same
        message thousands of times, so the scores are full of exact ties
        and a percentile can land on a value shared by 12% of lines. We
        therefore search the distinct scores for the one whose achieved
        alert rate is closest to the target, preferring to alarm slightly
        more when two are equally close.
        """
        finite = np.asarray(train_scores, float)
        finite = finite[np.isfinite(finite)]
        if len(finite) == 0:
            return 0.0
        values = np.unique(finite)
        rates = np.array([(finite > v).mean() for v in values])
        distance = np.abs(rates - self.alert_fraction)
        close = np.flatnonzero(distance <= distance.min() + 1e-12)
        return float(values[close[int(np.argmax(rates[close]))]])

    # -- scoring ----------------------------------------------------
    def score(self, messages: Sequence[str]) -> np.ndarray:
        """How far from normal is each line, in interquartile ranges?

        Every measurement is converted to |value - median| / IQR, and the
        line's score is the WORST of the eight: one thing being badly
        wrong is enough to be suspicious.
        """
        if self.median is None:
            raise RuntimeError("call fit() first")
        X = measure(list(messages))
        dev = np.abs(X - self.median) / self.iqr
        return np.minimum(dev, self.MAX_DEVIATION).max(axis=1)

    def predict(self, messages: Sequence[str]) -> np.ndarray:
        return (self.score(messages) > self.threshold).astype(int)

    # -- explanation ------------------------------------------------
    def explain(self, message: str) -> Explanation:
        """Break one line's score down, measurement by measurement."""
        X = measure([message])[0]
        dev = np.minimum(np.abs(X - self.median) / self.iqr, self.MAX_DEVIATION)
        rows = [(name, float(v), float(m), float(s), float(d))
                for name, v, m, s, d in zip(FEATURES, X, self.median, self.iqr, dev)]
        return Explanation(
            message=message, score=float(dev.max()), threshold=self.threshold,
            per_feature=rows, worst_feature=FEATURES[int(dev.argmax())],
        )

    def normal_profile(self) -> list:
        """What the detector considers normal - for display."""
        return [(n, float(m), float(s))
                for n, m, s in zip(FEATURES, self.median, self.iqr)]
