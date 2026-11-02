"""Run detectors A, B and C over the same scenario, end to end.

A  static          never adapts
B  naive adaptive  adapts when drift persists AND the new logs look
                   similar to known-normal ones (the vulnerable baseline)
C  spread-aware    same, but spread is part of the trust score, and when
                   it does adapt it only learns the new templates that
                   really are fleet-wide

A, B and C start from the SAME trained model (one training run, then a
copy each), so the only difference between them is the adaptation policy.

The run is streamed window by window, exactly as it would happen live: a
detector scores the logs in a window using what it knows at that moment,
and only then may it adapt.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .detector import Detector, DetectorConfig, SequenceSet, build_sequences
from .drift import DriftMonitor, assign_windows, window_table
from .embed import embed_dataframe
from .evaluate import per_period_metrics, summarize_detector
from .loaders import dataset_info, load_dataset
from .preprocess import add_masked_column, template_stats
from .simulate import (
    best_spread_host_type,
    simulate_disguised_attack,
    simulate_drift,
    time_at_fraction,
)
from .trust import ADAPT, TrustInputs, TrustPolicy
from .utils import load_config, set_seed

DETECTOR_NAMES = ["A_static", "B_naive", "C_spread_aware"]
DETECTOR_LABELS = {
    "A_static": "A - Static (never adapts)",
    "B_naive": "B - Naive adaptive (no spread check)",
    "C_spread_aware": "C - Spread-aware (ours)",
}


@dataclass
class ScenarioResult:
    """Everything a run produced, ready for the UI and for export."""

    dataset: str
    df: pd.DataFrame                       # every line, with scores and flags
    windows: pd.DataFrame                  # one row per window
    drift_history: pd.DataFrame
    decisions: Dict[str, pd.DataFrame] = field(default_factory=dict)
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_day: Dict[str, pd.DataFrame] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def adaptation_times(self, detector: str) -> List[pd.Timestamp]:
        frame = self.decisions.get(detector)
        if frame is None or frame.empty:
            return []
        return frame.loc[frame["decision"] == ADAPT, "timestamp"].tolist()


def _merge(base: dict, override: Optional[dict]) -> dict:
    out = dict(base)
    if override:
        out.update({k: v for k, v in override.items() if v is not None})
    return out


def run_scenario(
    cfg: Optional[dict] = None,
    dataset: str = "ait",
    drift_enabled: Optional[bool] = None,
    attack_enabled: Optional[bool] = None,
    drift_overrides: Optional[dict] = None,
    attack_overrides: Optional[dict] = None,
    demo_mode: Optional[bool] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    verbose: bool = False,
) -> ScenarioResult:
    """Build the scenario, train once, then replay it for A, B and C."""
    cfg = copy.deepcopy(cfg or load_config())
    set_seed(cfg["seed"])
    say = progress or (lambda frac, msg: print(f"[{frac:5.0%}] {msg}") if verbose else None)

    sim = cfg["simulate"]
    per_ds = (sim.get("per_dataset") or {}).get(dataset, {})
    drift_cfg = _merge(_merge(sim["drift"], per_ds.get("drift")), drift_overrides)
    attack_cfg = _merge(_merge(sim["attack"], per_ds.get("attack")), attack_overrides)
    if drift_enabled is not None:
        drift_cfg["enabled"] = drift_enabled
    if attack_enabled is not None:
        attack_cfg["enabled"] = attack_enabled

    # ---------------- 1. load ----------------
    say(0.02, f"loading {dataset}")
    df = load_dataset(dataset, cfg, demo_mode=demo_mode)
    if df.empty:
        raise ValueError(f"dataset {dataset} is empty - has it been downloaded?")
    info = dataset_info(dataset, cfg)
    df["is_drifted"] = False
    df["is_injected"] = False
    df["message_original"] = df["message"]

    fleet_sizes = df.groupby("host_type")["host"].nunique().to_dict()

    # ---------------- 2. simulate ----------------
    drift_summary, attack_summary, attack_examples = None, None, []
    if drift_cfg.get("enabled", True):
        host_type = drift_cfg.get("host_type")
        if host_type not in fleet_sizes:
            host_type = best_spread_host_type(df) or df["host_type"].iloc[0]
        say(0.06, f"simulating a benign update on {host_type}")
        result = simulate_drift(
            df,
            host_type=host_type,
            host_fraction=float(drift_cfg.get("host_fraction", 0.9)),
            start_fraction=float(drift_cfg.get("start_fraction", 0.5)),
            drift_type=str(drift_cfg.get("type", "reword")),
            seed=cfg["seed"],
        )
        df, drift_summary = result.df, result.summary()
        drift_summary["hosts"] = result.hosts

    if attack_cfg.get("enabled", True):
        host_type = attack_cfg.get("host_type")
        if host_type not in fleet_sizes:
            host_type = best_spread_host_type(df) or df["host_type"].iloc[0]
        say(0.10, f"injecting a disguised attack on {host_type}")
        result = simulate_disguised_attack(
            df,
            host_type=host_type,
            n_hosts=int(attack_cfg.get("n_hosts", 2)),
            start_fraction=float(attack_cfg.get("start_fraction", 0.6)),
            repeat_every_minutes=float(attack_cfg.get("repeat_every_minutes", 5)),
            retain=float(attack_cfg.get("retain", 0.95)),
            seed=cfg["seed"],
        )
        df, attack_summary = result.df, result.summary()
        attack_summary["hosts"] = result.hosts
        attack_summary["retain"] = float(attack_cfg.get("retain", 0.95))
        attack_examples = result.examples

    # ---------------- 3. templates and embeddings ----------------
    say(0.16, "masking messages into templates")
    df = add_masked_column(df)
    tmpl_stats = template_stats(df)
    say(0.22, f"embedding {tmpl_stats['unique_templates']:,} unique templates")
    df, store = embed_dataframe(df, cfg)
    df = df.reset_index(drop=True)

    # ---------------- 4. windows and sequences ----------------
    win_cfg = cfg["datasets"][dataset].get("drift_window") or {}
    df["window_id"] = assign_windows(
        df,
        mode=str(win_cfg.get("mode", "time")),
        minutes=float(win_cfg.get("minutes", cfg["drift"]["window_minutes"])),
        size=int(win_cfg.get("size", 100)),
    )
    windows = window_table(df)

    det_cfg = DetectorConfig.from_dict(cfg["detector"])
    det_cfg.seed = cfg["seed"]

    # Which lines may be used for training: before the cut, normal, and
    # untouched by either simulator.
    train_cut = time_at_fraction(df, float(cfg["detector"]["train_fraction"]))
    times = pd.to_datetime(df["timestamp"]).to_numpy()
    labels = df["label"].to_numpy()
    drifted = df["is_drifted"].to_numpy()
    injected = df["is_injected"].to_numpy()
    train_line = (times < np.datetime64(train_cut)) & (labels == 0) & ~drifted & ~injected

    # Sequences need groups with more history than the window size, inside
    # the training period. The HDFS 2k file is a RANDOM SAMPLE of the full
    # log, so its ~2,000 lines come from ~2,000 different blocks - about one
    # line each - and block-level sequences are impossible. Rather than
    # failing, fall back to a coarser grouping and say so loudly.
    say(0.28, "building sequences")
    group_note = None
    seqs, group_col = None, None
    for candidate in ("group_key", "source", "host"):
        if candidate not in df.columns:
            continue
        trial = build_sequences(df, det_cfg.window_size, group_col=candidate)
        if len(trial) and train_line[trial.line_idx].sum() > 0:
            seqs, group_col = trial, candidate
            if candidate != "group_key":
                sizes = df.groupby("group_key").size()
                group_note = (
                    f"No group_key has enough history in the training period (the largest "
                    f"has {int(sizes.max())} lines, the window size is "
                    f"{det_cfg.window_size}), so sequences are grouped by '{candidate}' "
                    f"instead. For HDFS this is because the 2k file is a random sample of "
                    f"blocks - use the full HDFS log for block-level sequences."
                )
                say(0.29, group_note)
            break
    if seqs is None:
        raise ValueError(
            "no training sequences could be built with any grouping - the training period "
            "is too short or the groups are too small for the configured window size"
        )

    # Source code per line, for the per-source thresholds.
    source_codes = pd.Categorical(df["source"]).codes

    line_to_seq = np.full(len(df), -1, dtype=np.int64)
    line_to_seq[seqs.line_idx] = np.arange(len(seqs))

    # ---------------- 5. train the shared base model ----------------
    train_mask = train_line[seqs.line_idx]
    say(0.34, f"training the shared base model on {int(train_mask.sum()):,} normal sequences")
    base = Detector(store, det_cfg, "base")
    fit_info = base.fit(seqs.subset(train_mask), verbose=verbose)

    # ---------------- 6. three copies, three policies ----------------
    detectors: Dict[str, Detector] = {}
    policies: Dict[str, TrustPolicy] = {}
    for name in DETECTOR_NAMES:
        det = copy.deepcopy(base)
        det.name = name
        detectors[name] = det
    policies["B_naive"] = TrustPolicy(
        cfg, "B_naive", use_spread=False,
        spread_supported=info["spread_supported"], use_rate_limit=False,
    )
    policies["C_spread_aware"] = TrustPolicy(
        cfg, "C_spread_aware", use_spread=True,
        spread_supported=info["spread_supported"], use_rate_limit=True,
    )

    # ---------------- 7. the drift monitor ----------------
    train_rows = df.loc[train_line, "emb_row"].to_numpy()
    monitor = DriftMonitor(
        reference=store.normalized(np.unique(train_rows)),
        gamma=cfg["drift"]["mmd_gamma"],
        threshold=float(cfg["drift"]["mmd_threshold"]),
        consecutive_windows=int(cfg["drift"]["consecutive_windows"]),
        max_points=int(cfg["drift"]["mmd_reference_size"]) // 2,
        seed=cfg["seed"],
    )

    # ---------------- 8. replay the timeline ----------------
    score_cols = {name: np.full(len(df), np.nan, dtype=np.float32) for name in DETECTOR_NAMES}
    pred_cols = {name: np.full(len(df), np.nan, dtype=np.float32) for name in DETECTOR_NAMES}
    nov_cols = {name: np.full(len(df), np.nan, dtype=np.float32) for name in DETECTOR_NAMES}

    test_windows = sorted(df.loc[times >= np.datetime64(train_cut), "window_id"].unique())
    spread_min_fraction = float(cfg["trust"].get("spread_min_fraction", 0.5))
    min_hosts = int(cfg["trust"]["spread_min_hosts"])
    drift_start_window = None
    if drift_summary is not None:
        later = df.loc[times >= np.datetime64(drift_summary["start_time"]), "window_id"]
        drift_start_window = int(later.min()) if len(later) else None

    # Detector A never adapts, so its scores can be computed once for the
    # whole test period instead of window by window.
    say(0.38, "scoring the static detector in one pass")
    static_done = False
    test_mask = np.isin(df["window_id"].to_numpy(), np.array(test_windows))
    test_idx = np.flatnonzero(test_mask)
    a_det = detectors["A_static"]
    a_pos = line_to_seq[test_idx]
    a_has = a_pos >= 0
    if a_has.any():
        a_sub = SequenceSet(seqs.X[a_pos[a_has]], seqs.y[a_pos[a_has]], test_idx[a_has],
                            seqs.group[a_pos[a_has]] if seqs.group is not None else None)
        a_scores = a_det.score_sequences(a_sub)
        score_cols["A_static"][test_idx[a_has]] = a_scores["score"]
        pred_cols["A_static"][test_idx[a_has]] = a_scores["pred"]
        nov_cols["A_static"][test_idx[a_has]] = a_scores["novelty"]
    if (~a_has).any():
        rows_nohist = df["emb_row"].to_numpy()[test_idx[~a_has]]
        grp_nohist = source_codes[test_idx[~a_has]]
        nov_cols["A_static"][test_idx[~a_has]] = a_det.novelty_for_rows(rows_nohist)
        score_cols["A_static"][test_idx[~a_has]] = a_det.novelty_score_for_rows(
            rows_nohist, grp_nohist)
    static_done = True

    window_groups = {w: g for w, g in df.groupby("window_id")}
    # Spread is judged against the hosts we have heard from over the last
    # K windows, not against every host that exists: a machine that logged
    # nothing cannot show the new pattern.
    lookback_k = int(cfg["trust"]["persistence_k"])
    recent: List[pd.DataFrame] = []

    for i, w in enumerate(test_windows):
        if progress and i % 5 == 0:
            progress(0.4 + 0.5 * i / max(len(test_windows), 1), f"replaying window {i+1}/{len(test_windows)}")
        wdf = window_groups[w]
        idx = wdf.index.to_numpy()
        rows = wdf["emb_row"].to_numpy()

        recent.append(wdf)
        if len(recent) > lookback_k:
            recent.pop(0)
        active = pd.concat(recent, ignore_index=True)
        active_fleet = active.groupby("host_type")["host"].nunique().to_dict()

        # -- the drift signal (shared: it does not depend on the detector)
        record = monitor.update(store.normalized(np.unique(rows)), window_id=int(w),
                                timestamp=wdf["timestamp"].min())

        seq_pos = line_to_seq[idx]
        has_seq = seq_pos >= 0
        sub = SequenceSet(seqs.X[seq_pos[has_seq]], seqs.y[seq_pos[has_seq]], idx[has_seq],
                          seqs.group[seq_pos[has_seq]] if seqs.group is not None else None)

        for name, det in detectors.items():
            if name == "A_static" and static_done:
                continue   # A never changes: already scored in one pass
            # -- score every line with what this detector knows right now
            if len(sub):
                scored = det.score_sequences(sub)
                score_cols[name][idx[has_seq]] = scored["score"]
                pred_cols[name][idx[has_seq]] = scored["pred"]
                nov_cols[name][idx[has_seq]] = scored["novelty"]
            if (~has_seq).any():
                # Not enough history for a prediction yet - novelty only.
                nov_cols[name][idx[~has_seq]] = det.novelty_for_rows(rows[~has_seq])
                score_cols[name][idx[~has_seq]] = det.novelty_score_for_rows(
                    rows[~has_seq], source_codes[idx[~has_seq]])

            # -- A never adapts
            if name not in policies:
                continue
            if not record["drift_detected"]:
                continue

            # -- the three checks
            new_rows = {int(r) for r in np.unique(rows) if int(r) not in det.known_templates}
            if not new_rows:
                continue
            new_vectors = store.normalized(np.array(sorted(new_rows)))
            persistence = monitor.persistence(int(cfg["trust"]["persistence_k"]))
            similarity = float(np.mean(det.bank.best_similarity(new_vectors)))
            spread = _spread_for_window(active, new_rows, active_fleet, min_hosts)

            before_examples = (
                wdf.loc[~wdf["emb_row"].isin(new_rows), "message_original"].head(3).tolist()
            )
            after_examples = wdf.loc[wdf["emb_row"].isin(new_rows), "message"].head(3).tolist()

            decision = policies[name].evaluate(
                TrustInputs(
                    window_id=int(w),
                    timestamp=wdf["timestamp"].min(),
                    persistence=persistence,
                    similarity=similarity,
                    spread=spread["spread"],
                    spread_available=spread["available"],
                    dominant_host_type=spread["host_type"],
                    hosts_with_pattern=spread["hosts_with_pattern"],
                    hosts_of_type=spread["hosts_of_type"],
                    n_new_templates=len(new_rows),
                    n_new_lines=spread["n_new_lines"],
                    examples_before=before_examples,
                    examples_after=after_examples,
                )
            )

            if decision.decision != ADAPT or len(sub) == 0:
                continue

            adapt_set = sub
            if name == "C_spread_aware" and info["spread_supported"]:
                # Spread-aware adaptation: learn only the new templates
                # that are genuinely fleet-wide. This is what stops an
                # attack riding along inside a real update window.
                trusted = _templates_passing_spread(
                    active, new_rows, active_fleet, spread_min_fraction
                )
                untrusted = new_rows - trusted
                if untrusted:
                    # A sequence is quarantined if an unadmitted template
                    # appears ANYWHERE in it - as the prediction target or
                    # anywhere in the context window.
                    #
                    # Filtering only the target is not enough. Detection of
                    # a disguised attack comes mostly from the PREDICTION
                    # score, and an adapter trained on windows that merely
                    # *contain* the attack still learns to expect it, which
                    # lowers its surprise just as effectively as putting it
                    # in the memory bank would.
                    bad = np.array(sorted(untrusted))
                    keep = ~(np.isin(sub.y, bad) | np.isin(sub.X, bad).any(axis=1))
                    adapt_set = sub.subset(keep)
                    decision.reason += (
                        f"; adapted on {int(keep.sum())}/{len(sub)} sequences, "
                        f"quarantining those touching {len(untrusted)} template(s) "
                        f"below {spread_min_fraction:.0%} host coverage"
                    )
            det.adapt(adapt_set, timestamp=wdf["timestamp"].min(), verbose=verbose)

    # ---------------- 9. results ----------------
    say(0.92, "computing metrics")
    for name in DETECTOR_NAMES:
        df[f"score_{name}"] = score_cols[name]
        df[f"pred_{name}"] = pred_cols[name]
        df[f"novelty_{name}"] = nov_cols[name]
        threshold = detectors[name].threshold or 0.0
        df[f"flag_{name}"] = (np.nan_to_num(score_cols[name], nan=0.0) > threshold).astype(int)

    scored = df[~np.isnan(score_cols["A_static"])].copy()
    metrics_rows, per_day = [], {}
    for name in DETECTOR_NAMES:
        times_adapted = detectors[name].adaptation_times
        first_adapt = None
        if attack_summary is not None and times_adapted:
            after_attack = [t for t in times_adapted if t >= attack_summary["start_time"]]
            first_adapt = min(after_attack) if after_attack else None
        metrics_rows.append(
            summarize_detector(
                scored, f"flag_{name}", DETECTOR_LABELS[name],
                detectors[name].n_adaptations, first_adapt, drift_start_window,
                static_flag_col="flag_A_static",
            )
        )
        per_day[name] = per_period_metrics(scored, f"flag_{name}", period="D")

    meta = {
        "dataset": dataset,
        "spread_supported": info["spread_supported"],
        "demo_mode": cfg["demo_mode"] if demo_mode is None else demo_mode,
        "lines": int(len(df)),
        "train_cut": train_cut,
        "train_sequences": int(fit_info["train_sequences"]),
        "threshold": fit_info["threshold"],
        "pred_threshold": fit_info["pred_threshold"],
        "novelty_threshold": fit_info["novelty_threshold"],
        "loss_history": fit_info["loss_history"],
        "templates": tmpl_stats,
        "fleet_sizes": fleet_sizes,
        "drift": drift_summary,
        "attack": attack_summary,
        "attack_examples": attack_examples,
        "drift_start_window": drift_start_window,
        "windows_replayed": len(test_windows),
        "sequence_group_column": group_col,
        "sequence_group_note": group_note,
        "detector_config": det_cfg.__dict__,
        "trust_config": cfg["trust"],
    }
    say(1.0, "done")

    return ScenarioResult(
        dataset=dataset,
        df=df,
        windows=windows,
        drift_history=monitor.history_frame(),
        decisions={n: policies[n].frame() for n in policies},
        metrics=pd.DataFrame(metrics_rows),
        per_day=per_day,
        meta=meta,
    )


# ----------------------------------------------------------------------
def _spread_for_window(wdf, new_rows, fleet_sizes, min_hosts) -> dict:
    from .trust import spread_check

    return spread_check(wdf, new_rows, fleet_sizes, min_hosts)


def _templates_passing_spread(
    wdf: pd.DataFrame, new_rows: set, fleet_sizes: dict, min_fraction: float
) -> set:
    """Which individual new templates are genuinely fleet-wide?

    For each new template, look at the host type it mostly appears on and
    ask what share of that type's ACTIVE hosts emitted it. A real update
    is emitted by most machines of a type; a foothold is not.
    """
    trusted = set()
    new_lines = wdf[wdf["emb_row"].isin(new_rows)]
    for row, group in new_lines.groupby("emb_row"):
        host_type = group["host_type"].value_counts().idxmax()
        fleet = int(fleet_sizes.get(host_type, 0))
        if fleet <= 0:
            continue
        coverage = group.loc[group["host_type"] == host_type, "host"].nunique() / fleet
        if coverage >= min_fraction:
            trusted.add(int(row))
    return trusted


# ----------------------------------------------------------------------
# Saving and loading a run, so the UI pages share one result
# ----------------------------------------------------------------------
def save_result(result: ScenarioResult, folder) -> "Path":
    """Write a run to disk as Parquet + JSON (small and portable)."""
    import json
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result.df.to_parquet(folder / "lines.parquet", index=False, compression="snappy")
    result.windows.to_parquet(folder / "windows.parquet", index=False)
    result.drift_history.to_parquet(folder / "drift.parquet", index=False)
    result.metrics.to_parquet(folder / "metrics.parquet", index=False)
    for name, frame in result.decisions.items():
        if not frame.empty:
            frame.to_parquet(folder / f"decisions_{name}.parquet", index=False)
    for name, frame in result.per_day.items():
        if not frame.empty:
            frame.to_parquet(folder / f"perday_{name}.parquet", index=False)
    (folder / "meta.json").write_text(json.dumps(result.meta, indent=2, default=str))
    return folder


def load_result(folder) -> ScenarioResult:
    """Read back a run saved by save_result."""
    import json
    from pathlib import Path

    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    decisions, per_day = {}, {}
    for name in DETECTOR_NAMES:
        dec = folder / f"decisions_{name}.parquet"
        if dec.exists():
            decisions[name] = pd.read_parquet(dec)
        day = folder / f"perday_{name}.parquet"
        if day.exists():
            per_day[name] = pd.read_parquet(day)
    return ScenarioResult(
        dataset=meta.get("dataset", "?"),
        df=pd.read_parquet(folder / "lines.parquet"),
        windows=pd.read_parquet(folder / "windows.parquet"),
        drift_history=pd.read_parquet(folder / "drift.parquet"),
        decisions=decisions,
        metrics=pd.read_parquet(folder / "metrics.parquet"),
        per_day=per_day,
        meta=meta,
    )


# ----------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    from .utils import project_path

    ap = argparse.ArgumentParser(description="Run detectors A, B and C over one scenario.")
    ap.add_argument("--dataset", default="ait", choices=["ait", "bgl", "hdfs"])
    ap.add_argument("--no-drift", action="store_true", help="skip the benign update")
    ap.add_argument("--no-attack", action="store_true", help="skip the disguised attack")
    ap.add_argument("--full", action="store_true", help="use the whole dataset, not demo mode")
    ap.add_argument("--out", default=None, help="where to save the run")
    args = ap.parse_args()

    res = run_scenario(
        dataset=args.dataset,
        drift_enabled=not args.no_drift,
        attack_enabled=not args.no_attack,
        demo_mode=not args.full,
        verbose=True,
    )
    out = args.out or project_path("results", f"scenario_{args.dataset}")
    save_result(res, out)
    print("\n" + "=" * 100)
    print(res.metrics.to_string(index=False))
    print("=" * 100)
    print(f"saved to {out}")
