"""Can a detector be tricked into learning an attack as normal?

This is the project's original research question, asked properly.

A detector that adapts must periodically accept recent traffic as the new
normal. If an attacker can get their own activity into that traffic, the
detector may absorb the attack and stop reporting it.

The experiment: re-fit each model on training data into which a known
fraction of real attack lines has been mixed, then measure how much of
the attack it still catches on a held-out period. Sweeping that fraction
shows how much of the data an attacker must control before the detector
goes blind - the detector's *breakdown point*.

    python -m src.robustness --dataset ait
    python -m src.robustness --dataset ait --poison-source dnsmasq   # targeted

By default the poison pool is every attack line of the validation period
(untargeted). On AIT that pool is mostly web scanning while the test
period is almost all DNS exfiltration, so the poison is not the attack
being detected. --poison-source restricts the pool to one log source, so
the attacker floods training with the same kind of attack the test period
contains; this measures the breakdown point of the detector for that attack.
"""

from __future__ import annotations

import argparse
import json
from typing import List, Optional

import numpy as np
import pandas as pd

from .benchmark import pick_threshold, score_metrics
from .models import MODELS, Context, make
from .run_benchmark import prepare
from .tune import three_way_split
from .utils import load_config, project_path, set_seed

# How much of the adaptation data the attacker supplies.
POISON_LEVELS = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90]

# Models worth testing: one per adaptation mechanism, plus the deep model.
DEFAULT_MODELS = ["lexical_stats", "novelty_knn", "lexical_novelty",
                  "template_frequency", "sequence_lstm"]


def poisoned_training_set(clean: pd.DataFrame, attack: pd.DataFrame,
                          fraction: float, seed: int = 42) -> pd.DataFrame:
    """Build a training set where `fraction` of the rows are attack lines.

    Which side we subsample depends on the target, so that every level is
    actually reachable and no line is ever duplicated:

      low fraction  -> keep all clean data, use only some attack lines
      high fraction -> use all attack lines, keep only some clean data

    Subsampling only one side would silently collapse several targets onto
    the same achieved ratio - with this data, 10% and 25% both came out at
    27.3%, so two points on the curve were really the same experiment.
    """
    if fraction <= 0 or attack.empty:
        return clean

    # Attack lines needed to make up `fraction` of (all clean + those lines).
    n_attack_needed = int(len(clean) * fraction / (1 - fraction)) if fraction < 1 else len(attack)
    if n_attack_needed <= len(attack):
        inject = attack.sample(n_attack_needed, random_state=seed)
        return pd.concat([clean, inject])

    # Not enough attack lines: use them all and thin out the clean data.
    n_clean = int(len(attack) * (1 - fraction) / fraction)
    keep = clean.sample(min(n_clean, len(clean)), random_state=seed)
    return pd.concat([keep, attack])


def attack_pool(val: pd.DataFrame, poison_source: Optional[str] = None) -> pd.DataFrame:
    """Attack lines the attacker may inject, taken from the validation period.

    Untargeted (default): every labelled attack line in validation. On AIT
    that pool is mostly web scanning while the test period is almost all
    DNS exfiltration, so the poison and the evaluated attack differ.

    Targeted (`poison_source`, e.g. "dnsmasq"): only attack lines from one
    log source, so the poison is the same kind of attack the test period
    contains. This is the experiment that measures the breakdown point of
    the median/IQR profile for the attack actually being detected.
    """
    attack = val[val["label"] == 1]
    if poison_source:
        attack = attack[attack["source"] == poison_source]
    return attack


def run(dataset: str, cfg: dict, models: Optional[List[str]] = None,
        quantile: float = 0.80, seeds: Optional[List[int]] = None,
        demo_mode: Optional[bool] = None, verbose: bool = True,
        poison_source: Optional[str] = None) -> pd.DataFrame:
    models = models or DEFAULT_MODELS
    seeds = seeds or [cfg["seed"]]
    set_seed(cfg["seed"])

    df, ctx, _ = prepare(dataset, cfg, demo_mode)
    train, val, test, _, _ = three_way_split(df)
    clean = train[train["label"] == 0]
    attack = attack_pool(val, poison_source)
    if attack.empty:
        raise ValueError(f"{dataset}: no attack lines available to poison with")

    if verbose:
        print(f"\n{'='*76}\n{dataset.upper()} - poisoning resistance\n{'='*76}")
        print(f"clean training lines {len(clean):,} | attack lines available "
              f"{len(attack):,} | test attacks {int((test['label']==1).sum()):,}")
        print("  poison pool by source: " + ", ".join(
            f"{s} {n:,}" for s, n in attack["source"].value_counts().items()))

    rows = []
    for name in models:
        if verbose:
            print(f"\n  {name}")
        for fraction in POISON_LEVELS:
            for seed in seeds:
                data = poisoned_training_set(clean, attack, fraction, seed)
                achieved = float((data["label"] == 1).mean())
                try:
                    model = make(name)
                    model.fit(data, ctx)
                    scores = model.score(test, ctx)
                    threshold = pick_threshold(model.train_scores(data, ctx), quantile)
                    m = score_metrics(test["label"].to_numpy(), scores, threshold)
                except Exception as exc:
                    if verbose:
                        print(f"    {fraction:.0%} FAILED: {type(exc).__name__}: {exc}")
                    continue
                rows.append({
                    "dataset": dataset, "model": name, "seed": seed,
                    "poison_target": fraction, "poison_achieved": achieved,
                    "recall": m.get("recall", float("nan")),
                    "precision": m.get("precision", float("nan")),
                    "f1": m.get("f1", float("nan")),
                    "roc_auc": m.get("roc_auc", float("nan")),
                    "train_lines": len(data),
                })
            if verbose and rows:
                last = [r for r in rows if r["model"] == name
                        and r["poison_target"] == fraction]
                if last:
                    mean_recall = float(np.mean([r["recall"] for r in last]))
                    print(f"    attacker supplies {achieved*100:5.1f}% of data "
                          f"-> catches {mean_recall*100:5.1f}% of the attack")

    frame = pd.DataFrame(rows)
    out = project_path(cfg["paths"]["results"], "robustness")
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{dataset}_targeted_{poison_source}" if poison_source else dataset
    frame.to_csv(out / f"{tag}.csv", index=False)

    # Breakdown point: the first poison level at which a model loses more
    # than half the detection it started with.
    summary = []
    for name, group in frame.groupby("model"):
        g = group.groupby("poison_target")["recall"].mean()
        baseline = g.get(0.0, float("nan"))
        broke = None
        if np.isfinite(baseline) and baseline > 0:
            for level, value in g.items():
                if level > 0 and value < 0.5 * baseline:
                    broke = level
                    break
        summary.append({
            "model": name, "clean_recall": baseline,
            "breakdown_at": broke,
            "survives_to": max([l for l in g.index if l == 0 or g[l] >= 0.5 * baseline],
                               default=0.0) if np.isfinite(baseline) and baseline > 0 else None,
        })
    pd.DataFrame(summary).to_csv(out / f"{tag}_summary.csv", index=False)
    if verbose:
        print(f"\nwrote {out / (tag + '.csv')}")
    return frame


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ait")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 7, 1234])
    ap.add_argument("--quantile", type=float, default=0.80)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--poison-source", default=None,
                    help="targeted poisoning: inject only attack lines from this "
                         "log source (e.g. dnsmasq); default uses every attack line")
    args = ap.parse_args()

    frame = run(args.dataset, cfg, args.models, args.quantile,
                args.seeds, demo_mode=not args.full,
                poison_source=args.poison_source)
    pivot = (frame.groupby(["model", "poison_target"])["recall"].mean()
             .unstack() * 100).round(1)
    print(f"\n{'='*76}\nRECALL (%) AFTER ADAPTING ON POISONED DATA\n{'='*76}")
    print(pivot.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
