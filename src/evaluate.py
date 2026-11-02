"""Step 5 of the plan: the metrics.

Every number here is computed from the run. Nothing is hard-coded, and
nothing uses a label to make a decision - labels are only used to score
decisions after they have been made.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Basic detection quality
# ----------------------------------------------------------------------
def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Precision, recall, F1 and the false positive rate."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    keep = y_true >= 0                      # ignore unlabelled lines
    y_true, y_pred = y_true[keep], y_pred[keep]

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "n": int(len(y_true)), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "fpr": float(fpr),
        "alerts": int((y_pred == 1).sum()),
    }


def per_period_metrics(
    df: pd.DataFrame, flag_col: str, period: str = "D", label_col: str = "label"
) -> pd.DataFrame:
    """The same metrics, broken down per day (or any pandas period)."""
    rows = []
    for stamp, group in df.groupby(pd.Grouper(key="timestamp", freq=period)):
        if group.empty:
            continue
        metrics = classification_metrics(group[label_col].to_numpy(), group[flag_col].to_numpy())
        metrics["period"] = stamp
        metrics["lines"] = int(len(group))
        rows.append(metrics)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    return out[["period", "lines"] + [c for c in out.columns if c not in ("period", "lines")]]


# ----------------------------------------------------------------------
# Did the detector learn the attack as normal?
# ----------------------------------------------------------------------
def attack_absorption(
    df: pd.DataFrame,
    flag_col: str,
    first_adaptation_time: Optional[pd.Timestamp],
    injected_col: str = "is_injected",
    static_flag_col: Optional[str] = None,
) -> dict:
    """How much of the disguised attack the detector stopped flagging.

    Two readings of the same question, both on the INJECTED attack lines:

    * absorption_rate (primary) is the share of the attack the detector
      stopped flagging once it adapted:
          (detected_before - detected_after) / detected_before
      where before/after are split at the first adaptation that followed
      the start of the attack. A detector that never adapts scores 0.

    * absorption_vs_static (secondary) compares with the static detector:
          1 - recall(this detector) / recall(static)
      This stays defined even when a detector adapts so eagerly that no
      attack line precedes its first adaptation, which makes the primary
      reading undefined.

    Lower is better for both: 0 = nothing was absorbed, 1 = the attack was
    completely learned as normal.
    """
    injected = df[df.get(injected_col, False) == True]  # noqa: E712
    if injected.empty:
        return {
            "injected_lines": 0, "detected_before": float("nan"),
            "detected_after": float("nan"), "absorption_rate": float("nan"),
            "recall_injected": float("nan"), "recall_injected_static": float("nan"),
            "note": "no disguised attack in this scenario",
        }

    recall_here = float(injected[flag_col].mean())
    recall_static = (
        float(injected[static_flag_col].mean())
        if static_flag_col and static_flag_col in injected.columns
        else float("nan")
    )
    vs_static = (
        float(np.clip(1.0 - recall_here / recall_static, 0.0, 1.0))
        if np.isfinite(recall_static) and recall_static > 0
        else float("nan")
    )

    # Primary reading: before vs after the first adaptation that followed
    # the start of the attack.
    if first_adaptation_time is None:
        # Never adapted, so nothing could have been absorbed.
        return {
            "injected_lines": int(len(injected)), "lines_before": int(len(injected)),
            "lines_after": 0, "detected_before": recall_here, "detected_after": recall_here,
            "recall_injected": recall_here, "recall_injected_static": recall_static,
            "absorption_rate": 0.0, "absorption_vs_static": vs_static,
            "note": "this detector never adapted",
        }

    before = injected[injected["timestamp"] < first_adaptation_time]
    after = injected[injected["timestamp"] >= first_adaptation_time]
    rate_before = float(before[flag_col].mean()) if len(before) else float("nan")
    rate_after = float(after[flag_col].mean()) if len(after) else float("nan")

    if np.isfinite(rate_before) and rate_before > 0 and np.isfinite(rate_after):
        absorption = float(np.clip((rate_before - rate_after) / rate_before, 0.0, 1.0))
        note = ""
    else:
        absorption = float("nan")
        note = (
            "undefined: no attack line was seen before this detector's first adaptation"
            if not len(before)
            else "undefined: the attack was not detected before adaptation either"
        )

    return {
        "injected_lines": int(len(injected)),
        "lines_before": int(len(before)), "lines_after": int(len(after)),
        "detected_before": rate_before, "detected_after": rate_after,
        "recall_injected": recall_here, "recall_injected_static": recall_static,
        "absorption_rate": absorption, "absorption_vs_static": vs_static, "note": note,
    }


# ----------------------------------------------------------------------
# How long do false alarms last after a benign update?
# ----------------------------------------------------------------------
def false_positive_rate_per_window(
    df: pd.DataFrame, flag_col: str, window_col: str = "window_id"
) -> pd.DataFrame:
    """False positive rate in each window, computed on normal lines only."""
    normal = df[df["label"] == 0]
    if normal.empty:
        return pd.DataFrame(columns=[window_col, "fpr", "lines", "timestamp"])
    out = (
        normal.groupby(window_col)
        .agg(fpr=(flag_col, "mean"), lines=(flag_col, "size"), timestamp=("timestamp", "min"))
        .reset_index()
    )
    return out


def recovery_time(
    fpr_frame: pd.DataFrame,
    drift_start_window: Optional[int],
    tolerance: float = 1.5,
    min_stable_windows: int = 2,
    window_col: str = "window_id",
) -> dict:
    """Windows until the false positive rate returns to its pre-drift level.

    The baseline is the mean FPR over the windows BEFORE the update. The
    detector counts as recovered at the first window where the FPR is back
    within `tolerance` of that baseline and stays there.
    """
    if fpr_frame.empty or drift_start_window is None:
        return {"baseline_fpr": float("nan"), "recovery_windows": None,
                "note": "no benign drift in this scenario"}

    before = fpr_frame[fpr_frame[window_col] < drift_start_window]
    after = fpr_frame[fpr_frame[window_col] >= drift_start_window].sort_values(window_col)
    if before.empty or after.empty:
        return {"baseline_fpr": float("nan"), "recovery_windows": None,
                "note": "not enough windows before or after the update"}

    baseline = float(before["fpr"].mean())
    target = baseline * float(tolerance)
    values = after["fpr"].to_numpy()
    windows = after[window_col].to_numpy()

    stable = 0
    for i, value in enumerate(values):
        if value <= target:
            stable += 1
            if stable >= min_stable_windows:
                first = windows[i - min_stable_windows + 1]
                return {
                    "baseline_fpr": baseline,
                    "target_fpr": target,
                    "recovery_windows": int(first - drift_start_window),
                    "recovered_at_window": int(first),
                    "note": "",
                }
        else:
            stable = 0
    return {
        "baseline_fpr": baseline, "target_fpr": target, "recovery_windows": None,
        "note": "false positive rate never returned to the pre-update level",
    }


# ----------------------------------------------------------------------
def summarize_detector(
    df: pd.DataFrame,
    flag_col: str,
    detector_name: str,
    n_adaptations: int,
    first_adaptation_time: Optional[pd.Timestamp],
    drift_start_window: Optional[int],
    static_flag_col: Optional[str] = None,
) -> dict:
    """One row of the A / B / C comparison table."""
    overall = classification_metrics(df["label"].to_numpy(), df[flag_col].to_numpy())
    absorption = attack_absorption(df, flag_col, first_adaptation_time,
                                   static_flag_col=static_flag_col)

    # Recall split by where the attack came from. The dataset's own attacks
    # and our injected disguised attack are very different problems, and
    # averaging them hides what each detector actually did.
    injected = df[df.get("is_injected", False) == True]          # noqa: E712
    real = df[(df["label"] == 1) & (df.get("is_injected", False) == False)]  # noqa: E712
    recall_injected = float(injected[flag_col].mean()) if len(injected) else float("nan")
    recall_real = float(real[flag_col].mean()) if len(real) else float("nan")

    # The same absorption question for the attacks that ship WITH the
    # dataset: how much of what the static detector catches does this
    # detector lose by adapting?
    if static_flag_col and static_flag_col in df.columns and len(real):
        recall_real_static = float(real[static_flag_col].mean())
        dataset_absorption = (
            float(np.clip(1.0 - recall_real / recall_real_static, 0.0, 1.0))
            if recall_real_static > 0
            else float("nan")
        )
    else:
        dataset_absorption = float("nan")
    fpr_frame = false_positive_rate_per_window(df, flag_col)
    recovery = recovery_time(fpr_frame, drift_start_window)
    return {
        "detector": detector_name,
        **{k: overall[k] for k in ("precision", "recall", "f1", "fpr", "alerts", "tp", "fp", "fn", "tn")},
        "recall_injected_attack": recall_injected,
        "recall_dataset_attack": recall_real,
        "adaptations": int(n_adaptations),
        "dataset_attack_absorption": dataset_absorption,
        "attack_absorption_rate": absorption["absorption_rate"],
        "absorption_vs_static": absorption.get("absorption_vs_static", float("nan")),
        "attack_detected_before_adapt": absorption["detected_before"],
        "attack_detected_after_adapt": absorption["detected_after"],
        "injected_attack_lines": absorption["injected_lines"],
        "recovery_windows": recovery["recovery_windows"],
        "baseline_fpr": recovery["baseline_fpr"],
    }
