"""Do the sentence embeddings earn their cost?

Every model is run twice on the same split: once with the real MiniLM
embeddings, once with random unit vectors. A model whose score does not
move never read the embeddings at all; a model that scores *better* with
random vectors is being actively misled by the semantics.

    python -m src.ablation --dataset ait
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .benchmark import pick_threshold, score_metrics
from .models import Context, make
from .run_benchmark import prepare
from .tune import three_way_split
from .utils import load_config, project_path, set_seed

MODELS = ["lexical_stats", "template_frequency", "novelty_knn",
          "pca_recon", "isolation_forest", "lof", "sequence_lstm"]


def run(dataset: str, cfg: dict, models=None, quantile: float = 0.80,
        demo_mode: bool | None = None, verbose: bool = True) -> pd.DataFrame:
    set_seed(cfg["seed"])
    models = models or MODELS
    df, ctx_real, _ = prepare(dataset, cfg, demo_mode)
    train, _, test, _, _ = three_way_split(df)
    train_normal = train[train["label"] == 0]

    rng = np.random.default_rng(cfg["seed"])
    junk = rng.normal(size=ctx_real.vectors.shape).astype(np.float32)
    junk /= np.linalg.norm(junk, axis=1, keepdims=True)
    ctx_junk = Context(vectors=junk, seed=cfg["seed"],
                       window_size=ctx_real.window_size)

    rows = []
    for name in models:
        got = {}
        for tag, ctx in (("real", ctx_real), ("random", ctx_junk)):
            try:
                model = make(name)
                model.fit(train_normal, ctx)
                scores = model.score(test, ctx)
                thr = pick_threshold(model.train_scores(train_normal, ctx), quantile)
                m = score_metrics(test["label"].to_numpy(), scores, thr)
                got[tag] = (m.get("f1", float("nan")), m.get("roc_auc", float("nan")))
            except Exception:
                got[tag] = (float("nan"), float("nan"))
        rows.append({"dataset": dataset, "model": name,
                     "f1_real": got["real"][0], "f1_random": got["random"][0],
                     "roc_real": got["real"][1], "roc_random": got["random"][1],
                     "gain": got["real"][0] - got["random"][0]})
        if verbose:
            r = rows[-1]
            print(f"  {name:20} F1 real {r['f1_real']:.3f}  random "
                  f"{r['f1_random']:.3f}  gain {r['gain']:+.3f}")

    frame = pd.DataFrame(rows)
    out = project_path(cfg["paths"]["results"], "ablation")
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / f"{dataset}.csv", index=False)
    if verbose:
        print(f"wrote {out / (dataset + '.csv')}")
    return frame


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ait")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    print(f"{args.dataset.upper()} - do embeddings help?")
    run(args.dataset, cfg, demo_mode=not args.full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
