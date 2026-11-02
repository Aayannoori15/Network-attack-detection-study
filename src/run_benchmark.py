"""Run every model on a dataset and report a comparison table.

    python -m src.run_benchmark --dataset ait
    python -m src.run_benchmark --dataset ait --models novelty_knn pca_recon
    python -m src.run_benchmark --dataset all --fast

Results are written to results/benchmark/<dataset>.csv so the UI can read
them without recomputing anything.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .benchmark import (BenchmarkResult, per_source_metrics, pick_threshold,
                        score_metrics, time_split)
from .embed import embed_dataframe
from .loaders import load_dataset
from .models import FAST_MODELS, MODELS, Context, make
from .preprocess import add_masked_column, template_stats
from .utils import load_config, project_path, set_seed


def prepare(dataset: str, cfg: dict, demo_mode: Optional[bool] = None):
    """Load, mask and embed one dataset. Shared by every model."""
    df = load_dataset(dataset, cfg, demo_mode=demo_mode)
    if df.empty:
        raise ValueError(f"{dataset} is empty - has it been downloaded?")
    df = add_masked_column(df)
    stats = template_stats(df)
    df, store = embed_dataframe(df, cfg)
    df = df.reset_index(drop=True)
    ctx = Context(
        vectors=store.normalized(),
        seed=int(cfg["seed"]),
        window_size=int(cfg["detector"]["window_size"]),
    )
    return df, ctx, stats


def run_one(name: str, split, ctx: Context, dataset: str,
            params: Optional[dict] = None, quantile: float = 0.99) -> BenchmarkResult:
    """Fit one model on the training period and score the test period."""
    params = params or {}
    model = make(name, **params)

    # Train on normal lines only - the premise of anomaly detection.
    train_normal = split.train[split.train["label"] == 0]
    if train_normal.empty:
        train_normal = split.train

    t0 = time.time()
    model.fit(train_normal, ctx)
    fit_s = time.time() - t0

    t0 = time.time()
    test_scores = model.score(split.test, ctx)
    score_s = time.time() - t0

    # Threshold comes from training scores, never from test labels.
    threshold = pick_threshold(model.train_scores(train_normal, ctx), quantile)

    overall = score_metrics(split.test["label"].to_numpy(), test_scores, threshold)
    per_src = per_source_metrics(split.test.reset_index(drop=True), test_scores, threshold)
    return BenchmarkResult(
        model=name, dataset=dataset, overall=overall, per_source=per_src,
        scores=test_scores, split=split.describe(),
        fit_seconds=fit_s, score_seconds=score_s, params=params,
    )


def run_dataset(dataset: str, cfg: dict, models: List[str],
                train_fraction: float = 0.3, demo_mode: Optional[bool] = None,
                quantile: float = 0.99, verbose: bool = True):
    set_seed(cfg["seed"])
    if verbose:
        print(f"\n{'='*78}\n{dataset.upper()}\n{'='*78}")
    df, ctx, stats = prepare(dataset, cfg, demo_mode)
    split = time_split(df, train_fraction)
    info = split.describe()
    if verbose:
        print(f"lines {len(df):,} | templates {stats['unique_templates']:,} | "
              f"compression {stats['compression']:.1f}x")
        print(f"train {info['train_lines']:,} lines to {info['cut']} | "
              f"test {info['test_lines']:,} lines, {info['test_attacks']:,} attacks "
              f"({info['test_attack_pct']:.1f}%)")

    results = []
    for name in models:
        if verbose:
            print(f"  {name:<22}", end="", flush=True)
        try:
            res = run_one(name, split, ctx, dataset, quantile=quantile)
        except Exception as exc:
            if verbose:
                print(f"FAILED: {type(exc).__name__}: {exc}")
            continue
        results.append(res)
        if verbose:
            o = res.overall
            if "note" in o:
                print(o["note"])
            else:
                print(f"F1 {o['f1']:.3f}  best-F1 {o['best_f1']:.3f}  "
                      f"PR-AUC {o['pr_auc']:.3f}  ROC {o['roc_auc']:.3f}  "
                      f"P {o['precision']:.3f}  R {o['recall']:.3f}  "
                      f"({res.fit_seconds:.0f}s fit)")
    return results, df, split, stats


def save(results: List[BenchmarkResult], dataset: str, stats: dict, cfg: dict) -> Path:
    out = project_path(cfg["paths"]["results"], "benchmark")
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([r.row() for r in results])
    table.to_csv(out / f"{dataset}.csv", index=False)
    frames = []
    for r in results:
        f = r.per_source.copy()
        f.insert(0, "model", r.model)
        frames.append(f)
    if frames:
        pd.concat(frames).to_csv(out / f"{dataset}_per_source.csv", index=False)
    meta = {"dataset": dataset, "templates": stats, "split": results[0].split if results else {}}
    (out / f"{dataset}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return out


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ait", help="ait | bgl | hdfs | all")
    ap.add_argument("--models", nargs="*", default=None,
                    help=f"subset of {sorted(MODELS)}")
    ap.add_argument("--fast", action="store_true", help="only the quick models")
    ap.add_argument("--full", action="store_true", help="use the whole dataset")
    ap.add_argument("--train-fraction", type=float, default=0.3)
    ap.add_argument("--quantile", type=float, default=0.99)
    args = ap.parse_args()

    models = args.models or (FAST_MODELS if args.fast else list(MODELS))
    datasets = ["ait", "bgl", "hdfs"] if args.dataset == "all" else [args.dataset]

    everything = []
    for ds in datasets:
        try:
            results, _, _, stats = run_dataset(
                ds, cfg, models, args.train_fraction,
                demo_mode=not args.full, quantile=args.quantile,
            )
        except Exception as exc:
            print(f"{ds}: FAILED - {exc}")
            continue
        if results:
            out = save(results, ds, stats, cfg)
            everything.extend(r.row() for r in results)
            print(f"  -> {out / (ds + '.csv')}")

    if everything:
        table = pd.DataFrame(everything)
        cols = ["dataset", "model", "f1", "best_f1", "pr_auc", "roc_auc",
                "precision", "recall", "fpr", "fit_s"]
        print(f"\n{'='*78}\nSUMMARY (sorted by best achievable F1)\n{'='*78}")
        print(table[[c for c in cols if c in table.columns]]
              .sort_values(["dataset", "best_f1"], ascending=[True, False])
              .round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
