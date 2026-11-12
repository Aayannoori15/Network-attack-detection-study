# Paper build

```bash
cd project && source .venv/bin/activate

python paper/make_figs.py      # results/ -> paper/figs/*.pdf  (vector, print-safe)
python paper/png_preview.py    # same figures as PNG, for eyeballing only
tectonic paper/paper.tex       # -> paper/paper.pdf   (9 pages)
```

`tectonic` fetches LaTeX packages on first run and caches them in
`~/Library/Caches/Tectonic` (~200 MB). No TeX Live install needed.

## Files

| File | What it is |
|---|---|
| `paper.tex` | the paper, single column, 10 pt, letter |
| `paper.pdf` | the build output |
| `make_figs.py` | all five figures, built from `results/` |
| `png_preview.py` | renders the same figures as PNG so you can look at them |
| `NUMBERS.md` | **read this** — maps every number in the paper to its source file |
| `audit_numbers.py` | re-verifies all 184 numeric and count claims against `results/` |
| `figs/` | `fig_*.pdf` ship in the paper; `png_fig_*.png` are previews only |

## Regenerating the threshold sweep

Figure 5 needs `results/paper/threshold_sweep_lexical_stats.csv`, which is not
produced by the normal pipeline. It skips the embedding stage entirely, since
this model never reads embeddings:

```python
import numpy as np, pandas as pd
from src.loaders import load_dataset
from src.models import Context, make
from src.tune import three_way_split
from src.benchmark import score_metrics, pick_threshold
from src.utils import load_config

cfg = load_config()
df = load_dataset("ait", cfg).reset_index(drop=True)
train, val, test, _, _ = three_way_split(df)
ctx = Context(vectors=np.zeros((1, 2), dtype=np.float32), seed=cfg["seed"])
m = make("lexical_stats"); tn = train[train.label == 0]
m.fit(tn, ctx)
tr, te, y = m.train_scores(tn, ctx), m.score(test, ctx), test["label"].to_numpy()
rows = []
for q in np.arange(0.50, 0.9951, 0.005):
    thr = pick_threshold(tr, float(q)); mm = score_metrics(y, te, thr)
    rows.append(dict(quantile=round(float(q), 4), threshold=float(thr),
                     precision=mm["precision"], recall=mm["recall"], f1=mm["f1"],
                     alert_rate=float((te >= thr).mean())))
pd.DataFrame(rows).to_csv("results/paper/threshold_sweep_lexical_stats.csv", index=False)
```

## Before submitting

- [ ] Fill in the affiliation — it is marked in red on page 1 and **will print red**
- [ ] Reformat to the venue's template (this is a generic single-column article)
- [ ] Verify the four citations I could not fetch in full: `wu2023representation`
      (venue/volume), `yu2024deep` (author list, ICSE'24 vs FSE'23),
      `lu2022blackbox` (author list), `jia2022certified` (page numbers)
- [ ] `goldstein2012`: authors, title and the HBOS formula were read from the
      authors' own PDF; the venue string (KI-2012 Poster and Demo Track,
      pp. 59-63) is the widely-used one but was not read off the proceedings.
      `kruegel2003`, `landauer2024critical` and `iglewicz1993` need no check --
      the first two were read from the papers, the third is a standard book
- [ ] Decide what to do about BGL/HDFS — see `NUMBERS.md`
- [ ] Decide whether to fix or keep the four below-chance baselines
