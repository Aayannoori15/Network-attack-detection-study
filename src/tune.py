"""Hyperparameter search, scored honestly.

The trap in tuning an anomaly detector is picking hyperparameters by test
F1 - that leaks the test labels into the model and every number afterwards
is optimistic. So the timeline is cut into THREE parts:

    train (fit)  |  validation (choose)  |  test (report)

Hyperparameters are chosen on validation, and the chosen model is reported
on test, which it has never influenced. The split is by time, so the model
never sees the future.

    python -m src.tune --dataset ait --model novelty_knn
    python -m src.tune --dataset ait --all
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .benchmark import pick_threshold, score_metrics, time_split
from .models import MODELS, Context, make
from .run_benchmark import prepare
from .utils import load_config, project_path, set_seed

# The grids. Deliberately small: a laptop CPU and an honest protocol beat
# a huge grid searched badly.
GRIDS: Dict[str, Dict[str, list]] = {
    "novelty_knn": {"bank_size": [1000, 4000, 12000]},
    "pca_recon": {"n_components": [4, 8, 16, 32, 64]},
    "isolation_forest": {
        "n_estimators": [100, 300],
        "max_samples": [256, 1024],
        "max_train": [20000],
    },
    "lof": {"n_neighbors": [5, 20, 50], "max_train": [10000]},
    "ocsvm": {"nu": [0.01, 0.05, 0.15], "max_train": [20000]},
    "lexical_stats": {},
    "lexical_iforest": {"n_estimators": [100, 300], "max_train": [20000]},
    "lexical_novelty": {"lexical_weight": [0.3, 0.5, 0.7], "bank_size": [4000]},
    "template_frequency": {},
    "per_source_frequency": {},
    "sequence_lstm": {
        "hidden_dim": [64, 128],
        "epochs": [3, 8],
        "lr": [1e-3, 3e-3],
    },
    "hybrid": {"novelty_weight": [0.3, 0.5, 0.7], "epochs": [5]},
}


def grid_points(grid: Dict[str, list]) -> List[dict]:
    if not grid:
        return [{}]
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def three_way_split(df: pd.DataFrame, train_frac: float = 0.3, val_frac: float = 0.2):
    """train | validation | test, cut by wall-clock time."""
    times = pd.to_datetime(df["timestamp"])
    span = times.max() - times.min()
    cut1 = times.min() + span * train_frac
    cut2 = times.min() + span * (train_frac + val_frac)
    return (df[times < cut1].copy(),
            df[(times >= cut1) & (times < cut2)].copy(),
            df[times >= cut2].copy(), cut1, cut2)


# The alert threshold is a parameter like any other, and a fixed 99th
# percentile is a poor default: for a heavy-tailed score the 99th
# percentile of NORMAL data can sit above most attacks, which gives a
# model with excellent ranking a terrible F1. So the quantile is searched
# on validation alongside the model's own hyperparameters.
QUANTILES = [0.80, 0.90, 0.95, 0.97, 0.99, 0.995]


def evaluate(model_name: str, params: dict, train, holdout, ctx: Context,
             quantile: float) -> dict:
    """Fit on train, score holdout, return metrics at one quantile."""
    model = make(model_name, **params)
    train_normal = train[train["label"] == 0]
    if train_normal.empty:
        train_normal = train
    t0 = time.time()
    model.fit(train_normal, ctx)
    scores = model.score(holdout, ctx)
    threshold = pick_threshold(model.train_scores(train_normal, ctx), quantile)
    m = score_metrics(holdout["label"].to_numpy(), scores, threshold)
    m["seconds"] = time.time() - t0
    m["quantile"] = quantile
    return m


def evaluate_all_quantiles(model_name: str, params: dict, train, holdout,
                           ctx: Context) -> list[dict]:
    """Fit once, then score at every candidate threshold.

    Fitting is the expensive part, so it must not be repeated per
    quantile.
    """
    model = make(model_name, **params)
    train_normal = train[train["label"] == 0]
    if train_normal.empty:
        train_normal = train
    t0 = time.time()
    model.fit(train_normal, ctx)
    scores = model.score(holdout, ctx)
    train_scores = model.train_scores(train_normal, ctx)
    seconds = time.time() - t0

    out = []
    for q in QUANTILES:
        m = score_metrics(holdout["label"].to_numpy(), scores,
                          pick_threshold(train_scores, q))
        m["quantile"] = q
        m["seconds"] = seconds
        out.append(m)
    return out


def tune_model(model_name: str, df: pd.DataFrame, ctx: Context,
               select_on: str = "pr_auc", quantile: float = 0.99,
               verbose: bool = True) -> dict:
    """Search the grid on validation, then report once on test."""
    train, val, test, cut1, cut2 = three_way_split(df)
    points = grid_points(GRIDS.get(model_name, {}))
    if verbose:
        print(f"\n{model_name}: {len(points)} configuration(s)")
        print(f"  train {len(train):,} | val {len(val):,} "
              f"({int((val['label']==1).sum()):,} attacks) | test {len(test):,} "
              f"({int((test['label']==1).sum()):,} attacks)")

    trials = []
    for params in points:
        try:
            for m in evaluate_all_quantiles(model_name, params, train, val, ctx):
                trials.append({"params": params, "quantile": m["quantile"],
                               **{k: m.get(k) for k in
                                  ("pr_auc", "roc_auc", "best_f1", "f1",
                                   "precision", "recall", "seconds")}})
        except Exception as exc:
            if verbose:
                print(f"    {params} FAILED: {type(exc).__name__}: {exc}")
            continue
        if verbose and trials:
            latest = [t for t in trials if t["params"] == params]
            best_q = max(latest, key=lambda t: (t.get("f1") or -1))
            print(f"    {str(params):<44} val {select_on}="
                  f"{latest[0].get(select_on, float('nan')):.4f}  "
                  f"best F1 {best_q['f1']:.4f} @ q={best_q['quantile']}")

    if not trials:
        return {"model": model_name, "error": "every configuration failed"}

    # Ranking quality picks the model; F1 at the chosen quantile picks the
    # threshold. Both decided on validation only.
    best_rank = max(trials, key=lambda t: (t.get(select_on) or -1))
    same = [t for t in trials if t["params"] == best_rank["params"]]
    best = max(same, key=lambda t: (t.get("f1") or -1))

    final = evaluate(model_name, best["params"], train, test, ctx, best["quantile"])
    if verbose:
        print(f"  best: {best['params']} @ quantile {best['quantile']}  "
              f"(val {select_on}={best_rank[select_on]:.4f}, val F1={best['f1']:.4f})")
        print(f"  TEST: F1 {final.get('f1', 0):.3f}  best-F1 {final.get('best_f1', 0):.3f}  "
              f"PR-AUC {final.get('pr_auc', 0):.3f}  ROC {final.get('roc_auc', 0):.3f}")
    return {
        "model": model_name,
        "best_params": best["params"],
        "best_quantile": best["quantile"],
        f"val_{select_on}": best_rank[select_on],
        "val_f1": best["f1"],
        "test": final,
        "trials": trials,
    }


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ait")
    ap.add_argument("--model", default=None)
    ap.add_argument("--all", action="store_true", help="tune every model")
    ap.add_argument("--select-on", default="pr_auc",
                    choices=["pr_auc", "roc_auc", "best_f1", "f1"])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--quantile", type=float, default=0.99)
    args = ap.parse_args()

    set_seed(cfg["seed"])
    df, ctx, stats = prepare(args.dataset, cfg, demo_mode=not args.full)
    names = list(GRIDS) if args.all else [args.model or "novelty_knn"]

    out_dir = project_path(cfg["paths"]["results"], "tuning")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name in names:
        res = tune_model(name, df, ctx, args.select_on, args.quantile)
        results.append(res)
        (out_dir / f"{args.dataset}_{name}.json").write_text(
            json.dumps(res, indent=2, default=str))

    rows = []
    for r in results:
        if "error" in r:
            continue
        t = r["test"]
        rows.append({
            "model": r["model"], "best_params": json.dumps(r["best_params"]),
            "quantile": r.get("best_quantile"),
            f"val_{args.select_on}": round(r[f"val_{args.select_on}"], 4),
            "test_f1": round(t.get("f1", 0), 4),
            "test_best_f1": round(t.get("best_f1", 0), 4),
            "test_pr_auc": round(t.get("pr_auc", 0), 4),
            "test_roc_auc": round(t.get("roc_auc", 0), 4),
            "test_precision": round(t.get("precision", 0), 4),
            "test_recall": round(t.get("recall", 0), 4),
        })
    if rows:
        table = pd.DataFrame(rows)
        # Tuning one model must not wipe the other rows: merge into whatever
        # is already on disk, replacing only the models we just re-ran.
        summary_path = out_dir / f"{args.dataset}_summary.csv"
        if summary_path.exists():
            previous = pd.read_csv(summary_path)
            keep = previous[~previous["model"].isin(table["model"])]
            table = pd.concat([keep, table], ignore_index=True)
        table = table.sort_values("test_pr_auc", ascending=False)
        table.to_csv(summary_path, index=False)
        print(f"\n{'='*78}\nTUNED RESULTS - {args.dataset.upper()}\n{'='*78}")
        print(table.to_string(index=False))
        print(f"\nwrote {out_dir / (args.dataset + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
