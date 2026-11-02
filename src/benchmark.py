"""Measured comparison of detection models.

Everything in this module answers one question: given logs with labels,
how well does a model separate attack lines from normal ones? No drift,
no adaptation, no trust score - those are a separate concern. Getting an
honest baseline first is what makes every later comparison meaningful.

The protocol is the same for every model:

  1. Split the timeline in two by TIME, never randomly. Training comes
     from the first part, evaluation from the second. A random split
     would let a model see the future, which inflates every score.
  2. Train only on lines labelled normal in the training period.
  3. Score every line in the test period.
  4. Pick a threshold on the TRAINING scores only, then report the
     metrics that threshold gives on the test period. Also report
     threshold-free metrics (ROC-AUC, PR-AUC, best achievable F1) so a
     bad threshold cannot hide a good scorer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


# ----------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------
@dataclass
class Split:
    """A time-ordered train/test split of one dataset."""

    train: pd.DataFrame
    test: pd.DataFrame
    cut: pd.Timestamp

    def describe(self) -> dict:
        return {
            "train_lines": len(self.train),
            "train_normal": int((self.train["label"] == 0).sum()),
            "train_attacks": int((self.train["label"] == 1).sum()),
            "test_lines": len(self.test),
            "test_attacks": int((self.test["label"] == 1).sum()),
            "test_attack_pct": float((self.test["label"] == 1).mean() * 100),
            "cut": self.cut,
        }


def time_split(df: pd.DataFrame, train_fraction: float = 0.3) -> Split:
    """Split by wall-clock time, not by row order or at random."""
    times = pd.to_datetime(df["timestamp"])
    cut = times.min() + (times.max() - times.min()) * float(train_fraction)
    return Split(df[times < cut].copy(), df[times >= cut].copy(), cut)


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def score_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Everything we report for one model on one test set."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    keep = (y_true >= 0) & np.isfinite(scores)
    y_true, scores = y_true[keep], scores[keep]
    if len(y_true) == 0 or y_true.sum() == 0:
        return {"n": int(len(y_true)), "note": "no labelled attacks in the test period"}

    pred = (scores > threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Threshold-free: how good is the SCORE, regardless of where we cut?
    try:
        roc = float(roc_auc_score(y_true, scores))
    except ValueError:
        roc = float("nan")
    pr_auc = float(average_precision_score(y_true, scores))
    prec_c, rec_c, _ = precision_recall_curve(y_true, scores)
    f1_curve = np.divide(2 * prec_c * rec_c, prec_c + rec_c,
                         out=np.zeros_like(prec_c), where=(prec_c + rec_c) > 0)
    best_f1 = float(f1_curve.max())

    return {
        "n": int(len(y_true)), "attacks": int(y_true.sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "roc_auc": roc, "pr_auc": pr_auc, "best_f1": best_f1,
        "threshold": float(threshold),
        "alert_rate": float(pred.mean()),
    }


def per_source_metrics(df: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    """The same metrics per log source - where a model wins or loses."""
    rows = []
    for source, group in df.groupby("source"):
        idx = group.index.to_numpy()
        pos = df.index.get_indexer(idx)
        m = score_metrics(group["label"].to_numpy(), scores[pos], threshold)
        if "note" in m:
            m = {"n": m["n"], "attacks": 0, "recall": float("nan"),
                 "precision": float("nan"), "f1": float("nan"), "fpr": float("nan")}
        m["source"] = source
        rows.append(m)
    out = pd.DataFrame(rows)
    cols = ["source", "n", "attacks", "precision", "recall", "f1", "fpr"]
    return out[[c for c in cols if c in out.columns]].sort_values("attacks", ascending=False)


def pick_threshold(train_scores: np.ndarray, quantile: float = 0.99) -> float:
    """Threshold from TRAINING scores only. No test label is consulted.

    `quantile` is read as a target: "alert on the top (1 - quantile) of
    normal traffic". That is not the same as the score at that quantile,
    because log files repeat the same message thousands of times and the
    scores are therefore full of exact ties. On one real run, 12.5% of
    normal lines scored *exactly* 7.000; the 90th-percentile score was
    also 7.000, so a strict `score > threshold` test alerted on 0% of
    traffic instead of the intended 10%.

    So we search the candidate thresholds for the one whose achieved
    alert rate is closest to the target, breaking ties toward a higher
    threshold (fewer false alarms).
    """
    finite = np.asarray(train_scores, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return 0.0

    target_rate = 1.0 - float(quantile)
    if target_rate <= 0:
        return float(np.nextafter(finite.max(), np.inf))

    # Candidates are the distinct scores; alerting uses `> threshold`, so
    # a threshold placed AT a value excludes every line tied to it.
    values = np.unique(finite)
    rates = np.array([(finite > v).mean() for v in values])
    distance = np.abs(rates - target_rate)

    # Ties are common and must be broken on purpose, not by floating-point
    # luck. Missing an attack costs more than one extra false alarm, so
    # among equally close candidates we take the one that alerts MORE.
    close = np.flatnonzero(distance <= distance.min() + 1e-12)
    best = close[int(np.argmax(rates[close]))]
    return float(values[best])


@dataclass
class BenchmarkResult:
    """One model, one dataset, one split."""

    model: str
    dataset: str
    overall: dict
    per_source: pd.DataFrame
    scores: np.ndarray
    split: dict
    fit_seconds: float = 0.0
    score_seconds: float = 0.0
    params: dict = field(default_factory=dict)

    def row(self) -> dict:
        r = {"model": self.model, "dataset": self.dataset}
        r.update({k: v for k, v in self.overall.items() if k != "note"})
        r["fit_s"] = round(self.fit_seconds, 1)
        r["score_s"] = round(self.score_seconds, 1)
        return r
