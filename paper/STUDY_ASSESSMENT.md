# Study assessment: advantages, disadvantages, and what to run before submitting

This file goes with `paper/paper_ieee.tex` (IEEE conference version, aimed at a
regional IEEE conference). Each point says where in the repo the evidence is.

## Advantages

| # | Advantage | Evidence in this repo |
|---|-----------|------------------------|
| A1 | **No leakage in the protocol.** Data is split by time into train 30%, validation 20% and test 50%. Models fit on normal training lines only, and test is scored once. | `src/tune.py` (`three_way_split`); the test that checks attack labels are never used for fitting (`tests/`) |
| A2 | **Strong, cheap detector for payload attacks.** Test ROC-AUC 0.963, PR-AUC 0.489, best F1 0.657. It stores 16 numbers, fits in 0.8 s and needs no GPU, parser or embedding model. | `LexicalStats` in `src/models.py`; `results/tuning/ait_summary.csv`; timings in `results/benchmark/ait.csv` |
| A3 | **Aggregation is isolated.** Same 8 features, max of robust z-scores vs. HBOS sum: 0.963 vs 0.729 ROC-AUC. | `LexicalHBOS` in `src/models.py`; `results/tuning/ait_lexical_hbos.json` |
| A4 | **Below-chance baselines are explained, not hidden.** With random vectors in place of MiniLM, every embedding detector rises above chance (e.g. LSTM 0.319 → 0.790). | `src/ablation.py`; `results/ablation/ait.csv` |
| A5 | **Robust to untargeted contamination.** ROC-AUC goes from 0.963 to 0.958 when 90% of training is earlier-phase attack traffic. The k-NN novelty and lexical+novelty detectors break. | `src/robustness.py`; `results/robustness/ait.csv` |
| A6 | **Interpretable alarms.** The arg-max feature says why a line fired, e.g. "length is 12 IQRs above median". | Eq. 1 in the paper |
| A7 | **Reproducible on a laptop.** Every paper number points to a committed CSV, and the repo has more than 90 unit tests. | `paper/NUMBERS.md`, `tests/` |

## Disadvantages

| # | Disadvantage | Evidence in this repo | Fix / mitigation |
|---|--------------|------------------------|------------------|
| D1 | **One dataset, effectively one test attack.** 99.7% of test attack lines are DNS exfiltration (dnsmasq). | README "Honest caveat"; `results/benchmark/ait_per_source.csv` | Run `src/attack_breakdown.py`; add more AIT v2 scenarios |
| D2 | **Weak on other attacks.** Validation PR-AUC is 0.639 (12th of 13) on the scan-dominated period, and 0 of 19 privilege-escalation lines are caught. | `results/tuning/ait_summary.csv` column `val_pr_auc` | Pair it with novelty/frequency detectors in an ensemble |
| D3 | **Poisoning is untargeted.** The pool is every validation attack (mostly web scans), so the poison is not the attack being detected. | `attack = val[val["label"] == 1]` in `src/robustness.py` | Run the new targeted mode: `--poison-source dnsmasq` |
| D4 | **Thresholds are unstable.** Scores are heavily tied. F1 is 0.657 for q in [0.875, 0.935], then 0 from q = 0.94. Validation picked q = 0.80 (F1 0.441). | `results/paper/threshold_sweep_lexical_stats.csv` | Tie-aware threshold (pick by score value), MAD scale with a real floor instead of `1e-6` |
| D5 | **Validation is labelled and 50% attacks.** Model and threshold selection uses labels a deployment would not have. | `results/tuning/*.json` | State it in the paper (done); try label-free selection later |
| D6 | **BGL/HDFS are only 2,000-line samples.** The detector scores F1 = 0 on both, so they are not used as evidence. | `results/benchmark/{bgl,hdfs}.csv` | Run full BGL/HDFS |
| D7 | **Offline, single retrain.** No drift, repeated retraining or adaptive attacker. | Threat model in paper §III | Future work |

## Corrections made relative to the first draft (`paper/paper.tex`)

- The draft's novelty claim was "no prior work poisons log anomaly detectors". This is false. The IEEE version now cites Cheng et al. (WWW'25), Azor et al. (ISC 2026) and LogPurge (arXiv 2511.14062).
- The draft said "9 of 17,114 attacks at the 99th percentile". That came from the two-way protocol. The IEEE version uses the three-way sweep: at q ≥ 0.94, recall is 0.
- The draft said the clean pool was "thinned to 12,554". That number is the total training size. The clean count is 1,255 at ρ = 0.90, and thinning starts at ρ = 0.50, not 0.75.
- The draft said the seed spread was "zero by construction". In fact the poison is resampled per seed (`random_state=seed`). The spread is small because from ρ = 0.50 every pool line is used.
- The draft cited "Have It Your Way" (IEEE TR 2021) for the dataset. The AIT v2 dataset is from Landauer et al., IEEE TDSC 2023.
- The draft did not explain why Table 2 and the ρ = 0 column of Table 3 differ. Robustness uses default hyperparameters with q = 0.80; Table 2 uses tuned settings. The paper now says so.

## Run these before submitting (about 10 minutes on a laptop)

```bash
source .venv/bin/activate
python -m pytest tests/test_breakdown_and_targeted.py -q        # new tests
python -m src.attack_breakdown --dataset ait                    # exact attack mix + per-source recall
python -m src.robustness --dataset ait --poison-source dnsmasq  # targeted poisoning
```

If the targeted run breaks the detector above ρ ≈ 0.5, as the median's 50%
breakdown point predicts, that is a good result. Add it to §VI-D as
"breakdown point measured". If it does not break, the robustness claim gets
much stronger. In both cases, replace the "first item of future work" sentence
with the measured number.
