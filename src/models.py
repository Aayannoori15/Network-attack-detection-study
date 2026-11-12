"""The models we compare.

Every model implements the same two calls:

    fit(train_df, ctx)   -> learn from NORMAL lines of the training period
    score(test_df, ctx)  -> one anomaly score per line, higher = more odd

`ctx` carries the shared, expensive artefacts (template embeddings) so no
model recomputes them. Models fall into three families:

  count/frequency  how rare is this template, and this template in this
                   host's recent history? Cheap, surprisingly strong.
  classical ML     Isolation Forest, LOF, one-class SVM, PCA
                   reconstruction - the standard unsupervised detectors,
                   fitted on embeddings.
  sequence         the next-log predictor: the only model that uses the
                   ORDER of events rather than their content alone.

Having the simple models in the comparison is the point. If a frequency
baseline matches a neural model, that is the finding, and it is one the
log anomaly detection literature keeps rediscovering.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Lexical features
# ----------------------------------------------------------------------
# A sentence embedding captures what a message MEANS. Some attacks are
# invisible at that level but obvious at the character level: DNS
# exfiltration encodes stolen bytes into sub-domains, which makes the
# line far longer and far higher in entropy than any real query, while
# still "meaning" the same thing - a DNS lookup. These features are
# cheap, interpretable, and catch exactly that class of attack.
import math
import re
from collections import Counter

_TOKEN_SPLIT = re.compile(r"[\s./:=,_\-]+")


def _entropy(text: str) -> float:
    """Shannon entropy of the characters, in bits."""
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


LEXICAL_NAMES = ["length", "entropy", "max_token_len", "mean_token_len",
                 "digit_ratio", "upper_ratio", "special_ratio", "n_tokens"]


def lexical_features(messages) -> np.ndarray:
    """Per-message character statistics, as a (n, 8) matrix.

    Computed once per distinct message and reused, because log files
    repeat the same text constantly.
    """
    cache: dict = {}
    out = np.zeros((len(messages), len(LEXICAL_NAMES)), dtype=np.float32)
    for i, msg in enumerate(messages):
        if msg in cache:
            out[i] = cache[msg]
            continue
        text = msg if isinstance(msg, str) else ""
        n = max(len(text), 1)
        tokens = [t for t in _TOKEN_SPLIT.split(text) if t]
        lengths = [len(t) for t in tokens] or [0]
        row = np.array([
            len(text),
            _entropy(text),
            max(lengths),
            float(np.mean(lengths)),
            sum(ch.isdigit() for ch in text) / n,
            sum(ch.isupper() for ch in text) / n,
            sum(not ch.isalnum() and not ch.isspace() for ch in text) / n,
            len(tokens),
        ], dtype=np.float32)
        cache[text] = row
        out[i] = row
    return out


# ----------------------------------------------------------------------
@dataclass
class Context:
    """Shared artefacts handed to every model."""

    vectors: np.ndarray                 # (n_templates, dim) unit-length
    seed: int = 42
    window_size: int = 10

    def rows(self, df: pd.DataFrame) -> np.ndarray:
        return df["emb_row"].to_numpy()

    def embed(self, df: pd.DataFrame) -> np.ndarray:
        return self.vectors[self.rows(df)]

    def lexical(self, df: pd.DataFrame) -> np.ndarray:
        """Character statistics of the ORIGINAL message, not the template.

        Masking deliberately removes the variable parts; for this family
        those parts are the signal, so we read the raw text.
        """
        for col in ("message", "raw", "masked"):
            if col in df.columns:
                return lexical_features(df[col].tolist())
        # Nothing textual available: return a constant, so the model is
        # uninformative rather than broken.
        return np.zeros((len(df), len(LEXICAL_NAMES)), dtype=np.float32)


class BaseModel:
    name = "base"

    def __init__(self, **params):
        self.params = params

    def fit(self, train: pd.DataFrame, ctx: Context) -> None:
        raise NotImplementedError

    def score(self, test: pd.DataFrame, ctx: Context) -> np.ndarray:
        raise NotImplementedError

    def fit_score(self, train, test, ctx):
        t0 = time.time()
        self.fit(train, ctx)
        t1 = time.time()
        s = self.score(test, ctx)
        return s, t1 - t0, time.time() - t1

    def train_scores(self, train: pd.DataFrame, ctx: Context) -> np.ndarray:
        """Scores on the training data - used to place the threshold."""
        return self.score(train, ctx)


# ----------------------------------------------------------------------
# Family 1: counting
# ----------------------------------------------------------------------
class TemplateFrequency(BaseModel):
    """How rare is this template in normal traffic?

    score = 1 / log(1 + count). A template never seen in training gets
    the maximum score. This is the simplest thing that could possibly
    work, and it is the baseline every deep model must beat.
    """

    name = "template_frequency"

    def fit(self, train, ctx):
        counts = train["emb_row"].value_counts()
        self.counts = counts.to_dict()
        self.max_score = 1.0

    def score(self, test, ctx):
        c = test["emb_row"].map(lambda r: self.counts.get(r, 0)).to_numpy(dtype=float)
        return 1.0 / np.log1p(1.0 + c)


class PerSourceFrequency(BaseModel):
    """Template rarity, but measured within each log source.

    A template that is common in the DNS log and absent from the auth log
    should still be surprising when it shows up in auth.
    """

    name = "per_source_frequency"

    def fit(self, train, ctx):
        self.counts = (
            train.groupby(["source", "emb_row"]).size().to_dict()
        )
        self.source_totals = train.groupby("source").size().to_dict()

    def score(self, test, ctx):
        out = np.empty(len(test), dtype=float)
        rows = test["emb_row"].to_numpy()
        srcs = test["source"].to_numpy()
        for i, (s, r) in enumerate(zip(srcs, rows)):
            c = self.counts.get((s, r), 0)
            out[i] = 1.0 / np.log1p(1.0 + c)
        return out


class NoveltyKNN(BaseModel):
    """Distance to the nearest known-normal template embedding.

    score = 1 - max cosine similarity to anything seen in training. This
    is the "memory bank" idea on its own, with no sequence model.
    """

    name = "novelty_knn"

    def fit(self, train, ctx):
        rows = np.unique(train["emb_row"].to_numpy())
        cap = int(self.params.get("bank_size", 4000))
        if len(rows) > cap:
            rng = np.random.default_rng(ctx.seed)
            rows = rows[rng.choice(len(rows), cap, replace=False)]
        self.bank = ctx.vectors[rows]

    def score(self, test, ctx):
        rows = test["emb_row"].to_numpy()
        uniq, inverse = np.unique(rows, return_inverse=True)
        sims = ctx.vectors[uniq] @ self.bank.T
        return (1.0 - sims.max(axis=1))[inverse]


# ----------------------------------------------------------------------
# Family 2: classical unsupervised ML on embeddings
# ----------------------------------------------------------------------
class SklearnModel(BaseModel):
    """Shared plumbing for the scikit-learn detectors."""

    name = "sklearn"

    def _make(self):
        raise NotImplementedError

    def _subsample(self, train, ctx):
        """These models are O(n^2)-ish, so cap the training set."""
        cap = int(self.params.get("max_train", 20000))
        X = ctx.embed(train)
        if len(X) > cap:
            rng = np.random.default_rng(ctx.seed)
            X = X[rng.choice(len(X), cap, replace=False)]
        return X

    def fit(self, train, ctx):
        self.model = self._make()
        self.model.fit(self._subsample(train, ctx))

    def score(self, test, ctx):
        # sklearn convention: higher score_samples = more normal.
        return -self.model.score_samples(ctx.embed(test))


class IsolationForestModel(SklearnModel):
    name = "isolation_forest"

    def _make(self):
        from sklearn.ensemble import IsolationForest

        return IsolationForest(
            n_estimators=int(self.params.get("n_estimators", 200)),
            max_samples=self.params.get("max_samples", "auto"),
            contamination=self.params.get("contamination", "auto"),
            random_state=int(self.params.get("seed", 42)),
            n_jobs=-1,
        )


class LOFModel(SklearnModel):
    name = "lof"

    def _make(self):
        from sklearn.neighbors import LocalOutlierFactor

        return LocalOutlierFactor(
            n_neighbors=int(self.params.get("n_neighbors", 20)),
            novelty=True, n_jobs=-1,
        )


class OneClassSVMModel(SklearnModel):
    name = "ocsvm"

    def _make(self):
        from sklearn.linear_model import SGDOneClassSVM

        # The kernel SVM is far too slow at this scale; the SGD variant
        # is the practical choice and is what a deployment would use.
        return SGDOneClassSVM(
            nu=float(self.params.get("nu", 0.05)),
            random_state=int(self.params.get("seed", 42)),
        )

    def score(self, test, ctx):
        return -self.model.decision_function(ctx.embed(test))


class PCAReconstruction(BaseModel):
    """How well does a low-rank model of normal traffic explain this line?

    Normal logs live near a low-dimensional subspace; an unusual line
    does not, so its reconstruction error is large. This is the method
    the log anomaly literature keeps finding hard to beat.
    """

    name = "pca_recon"

    def fit(self, train, ctx):
        from sklearn.decomposition import PCA

        X = ctx.embed(train)
        cap = int(self.params.get("max_train", 50000))
        if len(X) > cap:
            rng = np.random.default_rng(ctx.seed)
            X = X[rng.choice(len(X), cap, replace=False)]
        # The subspace must be strictly SMALLER than the input, or the
        # reconstruction is exact for every point and the "error" is just
        # floating-point noise. Cap at half the dimensions.
        n = int(self.params.get("n_components", 16))
        max_n = max(1, min(X.shape[1] - 1, len(X) - 1, X.shape[1] // 2))
        self.n_components = min(n, max_n)
        self.pca = PCA(n_components=self.n_components, random_state=ctx.seed)
        self.pca.fit(X)

    def score(self, test, ctx):
        X = ctx.embed(test)
        recon = self.pca.inverse_transform(self.pca.transform(X))
        return np.linalg.norm(X - recon, axis=1)


# ----------------------------------------------------------------------
# Family 3: lexical
# ----------------------------------------------------------------------
class LexicalStats(BaseModel):
    """How unusual are this line's character statistics?

    Each feature is turned into a robust z-score against the normal
    training data (median and IQR, so a few outliers cannot set the
    scale), and the score is the largest deviation across features.
    One oddly long, high-entropy line is enough.
    """

    name = "lexical_stats"

    def fit(self, train, ctx):
        X = ctx.lexical(train)
        self.median = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        self.scale = np.maximum(q75 - q25, 1e-6)

    def score(self, test, ctx):
        X = ctx.lexical(test)
        z = np.abs(X - self.median) / self.scale
        return z.max(axis=1)


class LexicalIsolationForest(SklearnModel):
    """Isolation Forest over the character statistics instead of embeddings."""

    name = "lexical_iforest"

    def _make(self):
        from sklearn.ensemble import IsolationForest

        return IsolationForest(
            n_estimators=int(self.params.get("n_estimators", 200)),
            random_state=int(self.params.get("seed", 42)), n_jobs=-1,
        )

    def _subsample(self, train, ctx):
        cap = int(self.params.get("max_train", 20000))
        X = ctx.lexical(train)
        if len(X) > cap:
            rng = np.random.default_rng(ctx.seed)
            X = X[rng.choice(len(X), cap, replace=False)]
        return X

    def score(self, test, ctx):
        return -self.model.score_samples(ctx.lexical(test))


class LexicalHBOS(BaseModel):
    """HBOS over the same eight character statistics.

    The controlled comparison for LexicalStats: identical features, a
    different way of turning them into one score. Goldstein and Dengel
    (KI-2012) build one histogram per feature, normalise each so its tallest
    bin is 1.0 - which is their way of giving every feature equal weight,
    the job median/IQR does for us - and then SUM the log inverse bin
    heights:

        HBOS(p) = sum_i log(1 / hist_i(p))

    So the only thing that differs from Eq. 1 of the paper is sum versus
    max. If the max matters, it shows up here.
    """

    name = "lexical_hbos"

    def fit(self, train, ctx):
        X = ctx.lexical(train)
        n, d = X.shape
        k = self.params.get("n_bins", "sqrt")
        self.k = max(2, int(np.sqrt(n)) if k == "sqrt" else int(k))
        self.edges, self.heights = [], []
        for j in range(d):
            col = X[:, j]
            lo, hi = float(col.min()), float(col.max())
            if hi <= lo:
                # Constant in training. Not "carries nothing": one bin of
                # height 1.0, so anything OFF that value is out of range and
                # scores the floor, which is the behaviour we want.
                self.edges.append(np.array([lo, lo]))
                self.heights.append(np.array([1.0]))
                continue
            counts, edges = np.histogram(col, bins=self.k, range=(lo, hi))
            h = counts.astype(float)
            h /= h.max() if h.max() > 0 else 1.0   # tallest bin -> 1.0
            self.edges.append(edges); self.heights.append(h)

    def score(self, test, ctx):
        X = ctx.lexical(test)
        # A value the training data never produced gets the largest possible
        # per-feature score rather than an infinite one.
        floor = float(self.params.get("density_floor", 1e-3))
        out = np.zeros(len(X), dtype=float)
        for j in range(X.shape[1]):
            edges, heights = self.edges[j], self.heights[j]
            nbin = len(heights)
            idx = np.digitize(X[:, j], edges[1:-1])      # 0 .. nbin-1
            dens = heights[np.clip(idx, 0, nbin - 1)]
            # out-of-range on either side is unseen, not merely rare
            outside = (X[:, j] < edges[0]) | (X[:, j] > edges[-1])
            dens = np.where(outside, 0.0, dens)
            out += np.log(1.0 / np.maximum(dens, floor))
        return out


class LexicalPlusNovelty(BaseModel):
    """Character statistics and template novelty, combined.

    These two see different attacks: novelty catches a message never
    written before, lexical statistics catch a message whose *shape* is
    wrong even if its wording is ordinary. Each is standardised on the
    training data before they are mixed, so neither dominates by scale.
    """

    name = "lexical_novelty"

    def fit(self, train, ctx):
        self.lex = LexicalStats(**self.params)
        self.nov = NoveltyKNN(**self.params)
        self.lex.fit(train, ctx)
        self.nov.fit(train, ctx)
        l, n = self.lex.score(train, ctx), self.nov.score(train, ctx)
        self._l = (float(np.median(l)), float(np.percentile(l, 75) - np.percentile(l, 25) + 1e-6))
        self._n = (float(np.median(n)), float(np.percentile(n, 75) - np.percentile(n, 25) + 1e-6))

    def score(self, test, ctx):
        l = (self.lex.score(test, ctx) - self._l[0]) / self._l[1]
        n = (self.nov.score(test, ctx) - self._n[0]) / self._n[1]
        w = float(self.params.get("lexical_weight", 0.5))
        return w * l + (1 - w) * n


# ----------------------------------------------------------------------
# Family 4: sequence
# ----------------------------------------------------------------------
class SequencePredictor(BaseModel):
    """Next-log prediction: the only model that uses event ORDER.

    Per host, the previous `window_size` embeddings predict the next one;
    the anomaly score is how wrong that prediction was. This is the
    DeepLog idea carried into semantic space.
    """

    name = "sequence_lstm"

    def fit(self, train, ctx):
        import torch

        from .detector import Detector, DetectorConfig, build_sequences

        cfg = DetectorConfig(
            window_size=ctx.window_size,
            model=self.params.get("arch", "lstm"),
            hidden_dim=int(self.params.get("hidden_dim", 128)),
            num_layers=int(self.params.get("num_layers", 1)),
            epochs=int(self.params.get("epochs", 5)),
            lr=float(self.params.get("lr", 1e-3)),
            batch_size=int(self.params.get("batch_size", 64)),
            seed=ctx.seed,
        )
        self.cfg = cfg
        self.ctx = ctx
        seqs = build_sequences(train.reset_index(drop=True), cfg.window_size)
        if len(seqs) == 0:
            self.detector = None
            return

        from .embed import EmbeddingStore

        store = EmbeddingStore(
            [""] * len(ctx.vectors), ctx.vectors.astype(np.float16), "precomputed"
        )
        self.detector = Detector(store, cfg, "seq")
        self.detector.fit(seqs, verbose=False)

    def score(self, test, ctx):
        from .detector import build_sequences

        out = np.zeros(len(test), dtype=float)
        if self.detector is None:
            return out
        # build_sequences reports POSITIONS within the frame it is given,
        # so it must be handed a frame whose index is 0..n-1.
        local = test.reset_index(drop=True)
        seqs = build_sequences(local, self.cfg.window_size)
        if len(seqs) == 0:
            return out
        scored = self.detector.score_sequences(seqs)
        idx = np.asarray(seqs.line_idx)
        valid = (idx >= 0) & (idx < len(out))
        out[idx[valid]] = scored["pred"][valid]
        # Lines without enough history fall back to novelty.
        missing = np.ones(len(out), dtype=bool)
        missing[idx[valid]] = False
        if missing.any():
            rows = local["emb_row"].to_numpy()[missing]
            out[missing] = self.detector.novelty_for_rows(rows)
        return out


# ----------------------------------------------------------------------
class HybridNoveltySequence(BaseModel):
    """Novelty and sequence surprise together, each standardised first.

    The two signals catch different things: novelty sees a message never
    written before, sequence surprise sees a familiar message in the
    wrong place. Combining them should beat either alone - whether it
    actually does is an empirical question this benchmark answers.
    """

    name = "hybrid"

    def fit(self, train, ctx):
        self.nov = NoveltyKNN(**self.params)
        self.seq = SequencePredictor(**self.params)
        self.nov.fit(train, ctx)
        self.seq.fit(train, ctx)
        # Standardise on training scores so neither term dominates.
        n, s = self.nov.score(train, ctx), self.seq.score(train, ctx)
        self._n = (float(np.mean(n)), float(np.std(n) + 1e-9))
        self._s = (float(np.mean(s)), float(np.std(s) + 1e-9))

    def score(self, test, ctx):
        n = (self.nov.score(test, ctx) - self._n[0]) / self._n[1]
        s = (self.seq.score(test, ctx) - self._s[0]) / self._s[1]
        w = float(self.params.get("novelty_weight", 0.5))
        return w * n + (1 - w) * s


# ----------------------------------------------------------------------
MODELS: Dict[str, type] = {
    LexicalStats.name: LexicalStats,
    LexicalIsolationForest.name: LexicalIsolationForest,
    LexicalPlusNovelty.name: LexicalPlusNovelty,
    TemplateFrequency.name: TemplateFrequency,
    PerSourceFrequency.name: PerSourceFrequency,
    LexicalHBOS.name: LexicalHBOS,
    NoveltyKNN.name: NoveltyKNN,
    IsolationForestModel.name: IsolationForestModel,
    LOFModel.name: LOFModel,
    OneClassSVMModel.name: OneClassSVMModel,
    PCAReconstruction.name: PCAReconstruction,
    SequencePredictor.name: SequencePredictor,
    HybridNoveltySequence.name: HybridNoveltySequence,
}

FAST_MODELS = ["template_frequency", "per_source_frequency", "novelty_knn",
               "lexical_stats", "lexical_novelty", "lexical_hbos", "pca_recon",
               "isolation_forest"]


def make(name: str, **params) -> BaseModel:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**params)
