"""Which attacks sit in which slice, and which of them does each detector catch?

The headline AIT numbers are dominated by one attack: almost every attack
line in the test period is DNS exfiltration logged by dnsmasq, while the
validation period is mostly web-server scanning. A single ROC-AUC over the
whole test period therefore says "how good is this detector at DNS
exfiltration", not "how good is it at attacks". This script makes that
visible instead of leaving it implicit.

It writes two files:

    results/breakdown/<dataset>_composition.csv
        attack lines per log source in train / validation / test
    results/breakdown/<dataset>_per_source.csv
        per model, per split, per log source: attack lines, recall at the
        tuned operating point, and ROC-AUC of that source's attacks against
        all normal lines of the same split

AIT label files name the attack step, but the loader keeps only a binary
label, so the log source is used as the attack-type proxy (dnsmasq ->
DNS exfiltration, apache_access -> scanning / web attacks, auth/audit ->
privilege escalation and user changes).

    python -m src.attack_breakdown --dataset ait
"""

from __future__ import annotations

import argparse
import json
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .benchmark import pick_threshold, score_metrics
from .models import make
from .run_benchmark import prepare
from .tune import three_way_split
from .utils import load_config, project_path, set_seed

DEFAULT_MODELS = ["lexical_stats", "template_frequency", "novelty_knn",
                  "lexical_novelty", "lexical_hbos"]


def composition(splits: dict) -> pd.DataFrame:
    """Attack lines per log source in each split."""
    rows = []
    for split, part in splits.items():
        attacks = part[part["label"] == 1]
        total = max(len(attacks), 1)
        for source, n in attacks["source"].value_counts().items():
            rows.append({
                "split": split,
                "source": source,
                "attack_lines": int(n),
                "share_of_split_attacks": float(n) / total,
                "split_lines": int(len(part)),
                "split_attack_lines": int(len(attacks)),
            })
    return pd.DataFrame(rows)


def per_source_metrics(part: pd.DataFrame, scores: np.ndarray,
                       threshold: float) -> List[dict]:
    """Recall and ROC-AUC for each source's attacks within one split.

    Uses the same alert rule as benchmark.score_metrics (score > threshold).
    ROC-AUC compares that source's attack lines against every normal line
    of the split, so it answers "how well does the score rank THIS attack
    above normal traffic".
    """
    labels = part["label"].to_numpy()
    sources = part["source"].to_numpy()
    scores = np.asarray(scores, dtype=float)
    normal = labels == 0
    rows = []
    for source in sorted(set(sources[labels == 1])):
        hit = (labels == 1) & (sources == source)
        recall = float((scores[hit] > threshold).mean()) if hit.any() else float("nan")
        y = np.r_[np.ones(hit.sum()), np.zeros(normal.sum())]
        s = np.r_[scores[hit], scores[normal]]
        try:
            roc = float(roc_auc_score(y, s))
        except ValueError:
            roc = float("nan")
        rows.append({"source": source, "attack_lines": int(hit.sum()),
                     "recall": recall, "roc_auc_vs_normal": roc})
    return rows


def tuned_setting(cfg: dict, dataset: str, model: str):
    """Best params and quantile chosen on validation by src.tune, if any."""
    path = project_path(cfg["paths"]["results"], "tuning") / f"{dataset}_{model}.json"
    if not path.exists():
        return {}, 0.80
    with open(path) as fh:
        obj = json.load(fh)
    return obj.get("best_params", {}) or {}, float(obj.get("best_quantile", 0.80))


def run(dataset: str, cfg: dict, models: Optional[List[str]] = None,
        demo_mode: Optional[bool] = None, verbose: bool = True):
    models = models or DEFAULT_MODELS
    set_seed(cfg["seed"])
    df, ctx, _ = prepare(dataset, cfg, demo_mode)
    train, val, test, _, _ = three_way_split(df)
    splits = {"train": train, "val": val, "test": test}

    comp = composition(splits)
    if verbose:
        print(f"\n{dataset.upper()} - attack lines per source and split")
        print(comp.pivot_table(index="source", columns="split",
                               values="attack_lines", fill_value=0).to_string())

    fit_on = train[train["label"] == 0]
    rows = []
    for name in models:
        params, quantile = tuned_setting(cfg, dataset, name)
        model = make(name, **params)
        model.fit(fit_on, ctx)
        threshold = pick_threshold(model.train_scores(fit_on, ctx), quantile)
        for split in ("val", "test"):
            part = splits[split]
            scores = model.score(part, ctx)
            overall = score_metrics(part["label"].to_numpy(), scores, threshold)
            rows.append({"model": name, "split": split, "source": "ALL",
                         "attack_lines": int((part["label"] == 1).sum()),
                         "recall": overall.get("recall", float("nan")),
                         "roc_auc_vs_normal": overall.get("roc_auc", float("nan")),
                         "pr_auc": overall.get("pr_auc", float("nan")),
                         "quantile": quantile})
            for r in per_source_metrics(part, scores, threshold):
                rows.append({"model": name, "split": split, **r,
                             "pr_auc": float("nan"), "quantile": quantile})
        if verbose:
            print(f"  {name}: done")

    per_source = pd.DataFrame(rows)
    out = project_path(cfg["paths"]["results"], "breakdown")
    out.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out / f"{dataset}_composition.csv", index=False)
    per_source.to_csv(out / f"{dataset}_per_source.csv", index=False)
    if verbose:
        view = per_source[per_source["split"] == "test"]
        print("\nTEST - recall / ROC-AUC per attack source")
        print(view.to_string(index=False))
        print(f"\nwrote {out}")
    return comp, per_source


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ait")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    run(args.dataset, cfg, args.models, demo_mode=not args.full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
