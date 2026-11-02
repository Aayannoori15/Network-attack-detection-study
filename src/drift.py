"""Step 4 of the pipeline: watching for drift.

Drift means "the logs coming in now no longer look like the logs we
trained on". We measure it with Maximum Mean Discrepancy (MMD), a
standard two-sample test: given a sample of reference (normal) embeddings
and the embeddings seen in the current time window, MMD is near zero when
the two come from the same distribution and grows as they diverge.

MMD with an RBF kernel, for samples X and Y:

    MMD^2 = mean k(x, x') + mean k(y, y') - 2 * mean k(x, y)

Drift is only called "detected" once the score stays above the threshold
for several windows in a row, so a single noisy window cannot trigger it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Splitting the timeline into windows
# ----------------------------------------------------------------------
def assign_windows(
    df: pd.DataFrame,
    mode: str = "time",
    minutes: int = 10,
    size: int = 100,
    time_col: str = "timestamp",
) -> np.ndarray:
    """Give every log line a window id.

    mode="time"  : fixed wall-clock windows (default 10 minutes). Right
                   for datasets with a steady log rate, like AIT.
    mode="count" : fixed number of lines per window. Right for datasets
                   whose timestamps are sparse and bursty - BGL_2k spans
                   seven months with only 2,000 lines, so ten-minute
                   windows would be almost all empty.
    """
    if mode == "count":
        return np.arange(len(df)) // int(size)
    times = pd.to_datetime(df[time_col])
    start = times.min()
    delta = (times - start).dt.total_seconds() / (60.0 * float(minutes))
    return delta.astype(int).to_numpy()


def window_table(df: pd.DataFrame, window_col: str = "window_id") -> pd.DataFrame:
    """One row per window: when it starts, how many lines, how many attacks."""
    grouped = df.groupby(window_col)
    out = grouped.agg(
        start=("timestamp", "min"),
        end=("timestamp", "max"),
        lines=("timestamp", "size"),
        attack_lines=("label", lambda s: int((s == 1).sum())),
        hosts=("host", "nunique"),
    ).reset_index()
    return out


# ----------------------------------------------------------------------
# MMD
# ----------------------------------------------------------------------
def median_heuristic_gamma(X: np.ndarray, max_points: int = 300, seed: int = 42) -> float:
    """Pick the RBF width from the data: gamma = 1 / median squared distance.

    This is the standard default and avoids hand-tuning a kernel width.
    """
    rng = np.random.default_rng(seed)
    if len(X) > max_points:
        X = X[rng.choice(len(X), max_points, replace=False)]
    if len(X) < 2:
        return 1.0
    sq = np.maximum(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1), 0.0)
    med = np.median(sq[np.triu_indices_from(sq, k=1)])
    return float(1.0 / med) if med > 0 else 1.0


def _rbf(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    # ||a-b||^2 = |a|^2 + |b|^2 - 2 a.b, computed without building a 3-D array.
    sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * (A @ B.T)
    return np.exp(-gamma * np.maximum(sq, 0.0))


def mmd2(X: np.ndarray, Y: np.ndarray, gamma: float) -> float:
    """Squared MMD between two samples (biased estimator)."""
    if len(X) == 0 or len(Y) == 0:
        return 0.0
    return float(_rbf(X, X, gamma).mean() + _rbf(Y, Y, gamma).mean() - 2.0 * _rbf(X, Y, gamma).mean())


# ----------------------------------------------------------------------
# The monitor
# ----------------------------------------------------------------------
@dataclass
class DriftMonitor:
    """Scores each window against a fixed reference sample of normal logs."""

    reference: np.ndarray                 # (n_ref, dim) normalised, from training
    gamma: Optional[float] = None
    threshold: float = 0.05
    consecutive_windows: int = 3
    max_points: int = 200                 # subsample big windows, for speed
    seed: int = 42
    _streak: int = field(default=0, init=False)
    history: list = field(default_factory=list, init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        if len(self.reference) > self.max_points:
            pick = self.rng.choice(len(self.reference), self.max_points, replace=False)
            self.reference = self.reference[pick]
        if self.gamma is None:
            self.gamma = median_heuristic_gamma(self.reference, seed=self.seed)

    def score(self, vectors: np.ndarray) -> float:
        """MMD^2 of one window against the reference sample."""
        if len(vectors) == 0:
            return 0.0
        if len(vectors) > self.max_points:
            vectors = vectors[self.rng.choice(len(vectors), self.max_points, replace=False)]
        return mmd2(self.reference, vectors, self.gamma)

    def update(self, vectors: np.ndarray, window_id=None, timestamp=None) -> dict:
        """Score a window and update the consecutive-windows counter."""
        value = self.score(vectors)
        above = value > self.threshold
        self._streak = self._streak + 1 if above else 0
        record = {
            "window_id": window_id,
            "timestamp": timestamp,
            "mmd": value,
            "above_threshold": bool(above),
            "streak": self._streak,
            "drift_detected": bool(self._streak >= self.consecutive_windows),
        }
        self.history.append(record)
        return record

    def persistence(self, k: int) -> float:
        """Fraction of the last k windows whose drift score was high.

        This is the first of the three trust-score checks.
        """
        if not self.history:
            return 0.0
        recent = self.history[-int(k):]
        return float(np.mean([r["above_threshold"] for r in recent]))

    def history_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)
