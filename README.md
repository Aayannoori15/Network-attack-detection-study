# Log Anomaly Detection — model comparison

Code for the paper *Character-Shape Statistics for Log Anomaly Detection:
Strengths, Attack Dependence and Behaviour Under Training-Set Poisoning*.
It compares a character-shape detector with twelve baseline anomaly detectors
on real system logs. Everything runs on a laptop CPU.

```bash
cd project && source .venv/bin/activate
streamlit run app/streamlit_app.py      # the demo
python -m src.run_benchmark --dataset ait   # (re)produce the numbers
python -m src.tune --dataset ait --all      # hyperparameter search
python -m src.robustness --dataset ait      # poisoning resistance
python -m pytest tests/ -q                  # test suite
```

## The pages

| Page | Answers |
|---|---|
| **1 Data** | What do the logs look like? How many machines, log types, attacks? |
| **2 Approach** | How does a raw log line become an anomaly score? |
| **3 Training** | What was trained, on what split, at what cost? Where is the alarm line drawn, and what did tuning choose? |
| **4 Comparison** | Which model wins, by how much, and on which log types? |
| **5 Robustness** | Can a detector be tricked into learning an attack as normal? |

## How a log line becomes a score

```
raw line → mask variables → template → embedding → model → anomaly score
```

1. **Mask.** Variable parts become placeholders, so the same kind of event
   collapses to one template.
   `Accepted password for jhall from 192.168.10.4 port 44321` →
   `Accepted password for jhall from <IP> port <NUM>`

   **Web logs are special.** In an HTTP log the URL *is* the event, so the
   endpoint is kept and only its volatile parts are masked. Collapsing it to
   `<PATH>` made a port scan look like an ordinary page view — see below.

2. **Embed.** Each *unique* template becomes a 384-d vector via
   `all-MiniLM-L6-v2`. Lines store an index, so nothing is embedded twice.

3. **Score.** A model trained only on normal logs scores every line.

4. **Threshold.** The 99th percentile of the *training* scores. Test labels
   are never consulted.

## The models

| Family | Models | Idea |
|---|---|---|
| counting | template frequency, per-source frequency, novelty (k-NN) | how rare is this template? |
| classical ML | Isolation Forest, LOF, one-class SVM, PCA reconstruction | standard unsupervised outlier detection on embeddings |
| **lexical** | lexical statistics, lexical + Isolation Forest, lexical + novelty, lexical + HBOS | character *shape* of the raw line: length, entropy, token sizes |
| sequence | LSTM next-log, hybrid | uses the *order* of events, not just content |

The simple models are in the comparison on purpose. If a counting baseline
matches a neural model, that is the result — and here it does.

## Measurement protocol

- **Time split, never random.** Train on the first part of the timeline, test
  on the later part. A random split lets a model see the future.
- **Train on normal lines only.** Attack labels exist in the training period
  but are never used as a signal (there is a test that asserts this).
- **Three-way split for tuning.** `train | validation | test`. Hyperparameters
  are chosen on validation; the winner is reported once on test.
- **PR-AUC and best-F1 are the headline metrics**, because attacks are rare and
  a badly placed threshold can hide a good scorer. The gap between F1 and
  best-F1 is threshold error, not model error.

## Results (AIT, demo window)

Two bugs accounted for almost all of the original poor performance.

**Bug 1 — masking destroyed the web attack signal.** In an HTTP log the URL
*is* the event, but it was being replaced with `<PATH>`, so an Nmap probe for
`/sdk` and a normal page request became the same template. 7,695 attack lines —
half the dataset — were invisible.

**Bug 2 — the alarm cut-off was fixed, and unachievable.** It was set at the
99th percentile of training scores. Log files repeat themselves, so thousands of
lines tie at identical scores: 12.5% of normal lines scored *exactly* 7.000. The
achievable alert rates jumped straight from 12.5% to 0.03% — nothing in between.
A fixed "top 1%" rule could not be satisfied at all.

| | before | after both fixes |
|---|---|---|
| F1 | 0.012 | **0.441** |
| attacks caught | 0.6% | **97%** |

Tuned leaderboard (settings chosen on validation, reported once on test):

| model | cut-off | F1 | catches | alarms real |
|---|---|---|---|---|
| **lexical statistics** | top 20% | **0.441** | 97% | 29% |
| lexical + novelty | top 20% | 0.289 | 98% | 17% |
| novelty (k-NN) | top 3% | 0.273 | 100% | 16% |
| template frequency | top 20% | 0.250 | 100% | 14% |
| PCA reconstruction | top 20% | 0.049 | 15% | 3% |
| LSTM next-log | top 20% | 0.033 | 10% | 2% |

**The F1 figure is unstable on this dataset, and that is itself a finding.**
Validation cannot separate the candidate cut-offs — "top 20%", "top 13%" and
"top 12.5%" score 0.307, 0.306 and 0.304 there, a spread of 0.003. On test the
same three give 0.441, 0.639 and 0.657. Validation selects the first, which
gives the lowest of the three on test. Reporting 0.639 would mean choosing with
hindsight on the test set, so **0.441 is the reported number**. The instability
traces back to the slices holding different attacks (see below).

**Why the simplest model wins.** The dominant attack hides stolen data inside
DNS subdomains, making lines 243 characters instead of 66. A sentence embedding
captures *meaning*, and both lines still mean "a DNS lookup". Character entropy
alone separates them at ROC-AUC 0.943.

**Caveat.** DNS exfiltration is 99.7% of the test slice, so solving it is
most of the headline number. The model catches 0 of the 19 privilege-escalation
lines. A fair summary: *effective at data exfiltration, untested elsewhere.*

## Layout

```
project/
  config.yaml              every parameter
  src/
    loaders.py             AIT / BGL / HDFS -> one schema
    preprocess.py          masking (incl. web-aware URL handling)
    embed.py               cached float16 embeddings of unique templates
    models.py              the 13 models, one interface
    benchmark.py           split + metrics
    run_benchmark.py       run every model, write results/benchmark/
    tune.py                three-way-split hyperparameter search
    robustness.py          poisoning-resistance experiment
  app/                     streamlit_app.py + one module per page
  scripts/                 data download, disk report, cache cleanup
  tests/                   unit and pipeline tests
  results/benchmark/       CSVs the UI reads
  results/tuning/          tuning outcomes
  results/robustness/      poisoning-resistance results
```

## Data

`python scripts/download_loghub.py --samples` for BGL/HDFS samples;
`python scripts/extract_ait.py --remote` streams ~124 MB of text logs out of
the 6.6 GB AIT archive without downloading it. Disk checks abort anything that
would leave under 2 GB free. See `scripts/disk_report.py`.
