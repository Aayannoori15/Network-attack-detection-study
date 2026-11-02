"""Step 3 of the pipeline: the anomaly detector itself.

The model is a next-log predictor. Given the last `window_size` log
embeddings of one host, it predicts the embedding of the next log. If the
next log is what the model expected, the prediction is close to the real
vector; if something unusual happens, it is not.

Two scores come out of this:

  anomaly (prediction) score = 1 - cos(predicted vector, actual vector)
  novelty score              = 1 - max cos(actual vector, memory bank)

The memory bank holds embeddings of logs the detector considers normal.
The novelty score catches a log that the model has simply never seen,
even when the sequence happens to be predictable.

Adaptation
----------
The trained model is FROZEN. On top of it sits a small bottleneck MLP -
the "adapter" - initialised to do nothing (a pure identity at the start).
Adapting means training only the adapter, which is a few thousand
parameters instead of the whole network, so it is fast and cannot destroy
what the model learned.

Every adaptation step mixes in old normal sequences from a replay buffer,
so the detector does not forget normal behaviour while learning the new.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .embed import EmbeddingStore


# ----------------------------------------------------------------------
# Turning a log table into training sequences
# ----------------------------------------------------------------------
@dataclass
class SequenceSet:
    """Sliding windows of log embeddings, grouped per host.

    X        (n, window) rows into the embedding store - the context
    y        (n,)        row of the log to predict
    line_idx (n,)        position of the predicted log in the DataFrame
    """

    X: np.ndarray
    y: np.ndarray
    line_idx: np.ndarray
    group: Optional[np.ndarray] = None   # calibration group of the target line

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def subset(self, mask: np.ndarray) -> "SequenceSet":
        return SequenceSet(
            self.X[mask], self.y[mask], self.line_idx[mask],
            None if self.group is None else self.group[mask],
        )


def build_sequences(
    df: pd.DataFrame,
    window_size: int,
    group_col: str = "group_key",
    emb_col: str = "emb_row",
    calib_col: str = "source",
) -> SequenceSet:
    """Build one sliding window per log line that has enough history.

    Windows never cross hosts: a sequence for host A only contains logs
    from host A, which is what makes "what does this host normally do"
    meaningful.
    """
    # Thresholds are calibrated per log source, so each sequence remembers
    # which source its target line came from.
    codes = None
    if calib_col in df.columns:
        codes = pd.Categorical(df[calib_col]).codes

    Xs, ys, idxs, grps = [], [], [], []
    for _, group in df.groupby(group_col, sort=False):
        rows = group[emb_col].to_numpy()
        where = group.index.to_numpy()      # position of each line in df
        gcodes = codes[where] if codes is not None else None
        if len(rows) <= window_size:
            continue
        for i in range(window_size, len(rows)):
            Xs.append(rows[i - window_size : i])
            ys.append(rows[i])
            idxs.append(where[i])
            grps.append(gcodes[i] if gcodes is not None else 0)
    if not Xs:
        return SequenceSet(
            np.zeros((0, window_size), np.int32), np.zeros(0, np.int32),
            np.zeros(0, np.int64), np.zeros(0, np.int32),
        )
    return SequenceSet(
        np.asarray(Xs, dtype=np.int32),
        np.asarray(ys, dtype=np.int32),
        np.asarray(idxs, dtype=np.int64),
        np.asarray(grps, dtype=np.int32),
    )


# ----------------------------------------------------------------------
# Memory bank - "what normal logs look like"
# ----------------------------------------------------------------------
class MemoryBank:
    """A capped set of normalised embeddings considered normal.

    Adding new vectors is exactly what makes a detector *absorb* a
    pattern: once a message is in the bank, its novelty score drops to
    nearly zero. That is the mechanism the poisoning attack abuses.
    """

    def __init__(self, dim: int, max_size: int, seed: int = 42):
        self.dim = dim
        self.max_size = int(max_size)
        self.rng = np.random.default_rng(seed)
        self.vectors = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.vectors.shape[0])

    def add(self, vectors: np.ndarray) -> int:
        """Add normalised vectors, keeping a random sample if over budget."""
        if vectors.size == 0:
            return 0
        vectors = np.unique(np.asarray(vectors, dtype=np.float32), axis=0)
        self.vectors = np.vstack([self.vectors, vectors]) if len(self) else vectors
        if len(self) > self.max_size:
            keep = self.rng.choice(len(self), size=self.max_size, replace=False)
            self.vectors = self.vectors[keep]
        return int(vectors.shape[0])

    def novelty(self, vectors: np.ndarray) -> np.ndarray:
        """1 - (best cosine similarity to anything in the bank)."""
        if len(self) == 0 or vectors.size == 0:
            return np.ones(len(vectors), dtype=np.float32)
        sims = np.asarray(vectors, dtype=np.float32) @ self.vectors.T
        return (1.0 - sims.max(axis=1)).astype(np.float32)

    def best_similarity(self, vectors: np.ndarray) -> np.ndarray:
        """The similarity side of the same computation (used by the trust score)."""
        return 1.0 - self.novelty(vectors)


# ----------------------------------------------------------------------
# Replay buffer - protection against forgetting
# ----------------------------------------------------------------------
class ReplayBuffer:
    """Keeps a random sample of old normal sequences.

    Every adaptation step trains on (new sequences + a replay sample), so
    the adapter cannot drift away from normal behaviour it already knew.
    """

    def __init__(self, max_size: int, seed: int = 42):
        self.max_size = int(max_size)
        self.rng = np.random.default_rng(seed)
        self.X = None
        self.y = None

    def __len__(self) -> int:
        return 0 if self.X is None else int(self.X.shape[0])

    def add(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(X) == 0:
            return
        self.X = X.copy() if self.X is None else np.vstack([self.X, X])
        self.y = y.copy() if self.y is None else np.concatenate([self.y, y])
        if len(self) > self.max_size:
            keep = self.rng.choice(len(self), size=self.max_size, replace=False)
            self.X, self.y = self.X[keep], self.y[keep]

    def sample(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if len(self) == 0 or n <= 0:
            return np.zeros((0, 0), np.int32), np.zeros(0, np.int32)
        n = min(n, len(self))
        pick = self.rng.choice(len(self), size=n, replace=False)
        return self.X[pick], self.y[pick]


# ----------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------
class Adapter(nn.Module):
    """Bottleneck MLP with a residual connection, initialised to identity.

    out = x + W2(relu(W1(x)))   with W2 = 0 at the start

    Because W2 starts at zero the adapter does nothing until it is
    trained, so switching adaptation on never changes the baseline.
    """

    def __init__(self, dim: int, bottleneck: int):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(torch.relu(self.down(x)))


class NextLogPredictor(nn.Module):
    """Predict the next log embedding from the previous ones."""

    def __init__(self, dim: int, hidden: int, layers: int, adapter_dim: int, kind: str = "lstm"):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.encoder = nn.LSTM(dim, hidden, num_layers=layers, batch_first=True)
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=4, dim_feedforward=hidden, batch_first=True, dropout=0.1
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=max(2, layers))
            self.pos = nn.Parameter(torch.zeros(1, 64, dim))
        else:
            raise ValueError(f"unknown model kind: {kind}")
        self.head = nn.Linear(hidden if kind == "lstm" else dim, dim)
        self.adapter = Adapter(dim, adapter_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (batch, window, dim) -> predicted next embedding (batch, dim)."""
        if self.kind == "lstm":
            out, _ = self.encoder(seq)
            last = out[:, -1, :]
        else:
            x = seq + self.pos[:, : seq.shape[1], :]
            last = self.encoder(x)[:, -1, :]
        return self.adapter(self.head(last))

    def freeze_base(self) -> None:
        """Freeze everything except the adapter (used before adaptation)."""
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith("adapter.")


# ----------------------------------------------------------------------
# The detector that ties it all together
# ----------------------------------------------------------------------
@dataclass
class DetectorConfig:
    window_size: int = 10
    model: str = "lstm"
    hidden_dim: int = 128
    num_layers: int = 1
    adapter_dim: int = 32
    epochs: int = 5
    lr: float = 1e-3
    batch_size: int = 64
    memory_bank_size: int = 2000
    replay_buffer_size: int = 512
    adapt_epochs: int = 3
    threshold_quantile: float = 0.99
    calibration_fraction: float = 0.2     # tail of the training period held out
    min_novelty_threshold: float = 0.02   # floor, see fit()
    score_combine: str = "max"
    seed: int = 42

    @classmethod
    def from_dict(cls, cfg: dict) -> "DetectorConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in cfg.items() if k in known})


class Detector:
    """Train once, then score logs and (optionally) adapt over time."""

    def __init__(self, store: EmbeddingStore, cfg: DetectorConfig, name: str = "detector"):
        torch.manual_seed(cfg.seed)
        self.cfg = cfg
        self.name = name
        self.store = store
        # Unit-length vectors, so a dot product is the cosine similarity.
        # Normalising once here saves re-doing it on every window.
        self.norm_vectors = store.normalized()
        self.vectors = torch.from_numpy(self.norm_vectors)
        self.model = NextLogPredictor(
            store.dim, cfg.hidden_dim, cfg.num_layers, cfg.adapter_dim, cfg.model
        )
        self.bank = MemoryBank(store.dim, cfg.memory_bank_size, cfg.seed)
        self.replay = ReplayBuffer(cfg.replay_buffer_size, cfg.seed)
        # Two thresholds, each calibrated on held-out normal data, and a
        # combined score expressed as "how many times over its own
        # threshold" - so a single line at 1.0 means "alert" in every plot.
        self.pred_threshold: Optional[float] = None
        self.novelty_threshold: Optional[float] = None
        # Per-source thresholds. Log sources differ enormously in how fast
        # they mint new templates - a DNS log with random sub-domains is
        # novel almost by definition, an auth log is not - so one global
        # threshold is set by the noisiest source and leaves every other
        # source effectively unmonitored.
        self.pred_threshold_by_group: dict[int, float] = {}
        self.novelty_threshold_by_group: dict[int, float] = {}
        self.min_group_calib = 100
        self.threshold: float = 1.0
        self.n_adaptations = 0
        self.adaptation_times: list = []
        # Templates the detector has been trained on / adapted to.
        self.known_templates: set[int] = set()

    # -- helpers ----------------------------------------------------
    def _vec(self, rows: np.ndarray) -> torch.Tensor:
        return self.vectors[torch.from_numpy(np.ascontiguousarray(rows)).long()]

    def _predict(self, X: np.ndarray, batch: int = 512) -> torch.Tensor:
        """Predicted next-embedding for every sequence (no gradients)."""
        self.model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                outs.append(self.model(self._vec(X[i : i + batch])))
        return torch.cat(outs) if outs else torch.zeros(0, self.store.dim)

    @staticmethod
    def _cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.cosine_similarity(a, b, dim=1)

    # -- training ---------------------------------------------------
    def fit(self, seqs: SequenceSet, verbose: bool = False) -> dict:
        """Train the base model on normal sequences from the training period."""
        if len(seqs) == 0:
            raise ValueError("no training sequences - the training period is too short")
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        n = len(seqs)
        rng = np.random.default_rng(self.cfg.seed)
        history = []

        self.model.train()
        for epoch in range(self.cfg.epochs):
            order = rng.permutation(n)
            total = 0.0
            for i in range(0, n, self.cfg.batch_size):
                pick = order[i : i + self.cfg.batch_size]
                pred = self.model(self._vec(seqs.X[pick]))
                target = self._vec(seqs.y[pick])
                loss = (1 - self._cosine(pred, target)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss) * len(pick)
            history.append(total / n)
            if verbose:
                print(f"  [{self.name}] epoch {epoch + 1}/{self.cfg.epochs} loss {history[-1]:.4f}")

        self.model.freeze_base()

        # --- calibrate the two thresholds -------------------------------
        # The last slice of the training period is held out. The memory
        # bank is filled from the earlier part only, so the held-out logs
        # are scored by a detector that has not memorised them - which is
        # the situation at test time. Thresholds are the high quantile of
        # those scores. No test data and no label is involved.
        n_calib = max(1, int(n * self.cfg.calibration_fraction))
        fit_part, calib_part = seqs.subset(np.arange(n) < n - n_calib), seqs.subset(
            np.arange(n) >= n - n_calib
        )
        self.bank.add(self.norm_vectors[np.unique(fit_part.y)])
        calib = self.score_sequences(calib_part if len(calib_part) else seqs)

        q = self.cfg.threshold_quantile
        self.pred_threshold = float(np.quantile(calib["pred"], q))
        # A floor stops the novelty threshold collapsing to zero when every
        # held-out template happens to be one the bank already contains.
        self.novelty_threshold = max(
            float(np.quantile(calib["novelty"], q)), float(self.cfg.min_novelty_threshold)
        )

        # Per-source thresholds where there is enough calibration data.
        calib_groups = calib_part.group if len(calib_part) else None
        if calib_groups is not None and len(calib_groups) == len(calib["pred"]):
            for g in np.unique(calib_groups):
                sel = calib_groups == g
                if int(sel.sum()) < self.min_group_calib:
                    continue
                self.pred_threshold_by_group[int(g)] = float(
                    np.quantile(calib["pred"][sel], q))
                self.novelty_threshold_by_group[int(g)] = max(
                    float(np.quantile(calib["novelty"][sel], q)),
                    float(self.cfg.min_novelty_threshold))

        # Now the whole training period counts as normal.
        self.bank.add(self.norm_vectors[np.unique(seqs.y)])
        self.replay.add(seqs.X, seqs.y)
        self.known_templates.update(np.unique(seqs.X).tolist())
        self.known_templates.update(np.unique(seqs.y).tolist())
        return {
            "loss_history": history,
            "threshold": self.threshold,
            "pred_threshold": self.pred_threshold,
            "novelty_threshold": self.novelty_threshold,
            "train_sequences": n,
            "calibration_sequences": len(calib_part),
        }

    # -- scoring ----------------------------------------------------
    def score_sequences(self, seqs: SequenceSet) -> dict:
        """Prediction score, novelty score and the combined score."""
        if len(seqs) == 0:
            empty = np.zeros(0, dtype=np.float32)
            return {"pred": empty, "novelty": empty, "score": empty}
        pred = self._predict(seqs.X)
        actual = self._vec(seqs.y)
        pred_score = (1 - self._cosine(pred, actual)).numpy().astype(np.float32)
        # Novelty depends only on WHICH TEMPLATE a line uses, so compute it
        # once per distinct template and fan the answer back out. On a
        # window of 150k lines with 2k bank entries this is the difference
        # between seconds and minutes.
        uniq, inverse = np.unique(seqs.y, return_inverse=True)
        novelty = self.bank.novelty(self.norm_vectors[uniq])[inverse]
        return {"pred": pred_score, "novelty": novelty,
                "score": self._combine(pred_score, novelty, seqs.group)}

    def _thresholds_for(self, groups: Optional[np.ndarray], n: int):
        """Per-row (pred, novelty) thresholds, falling back to the global ones."""
        pred_t = np.full(n, self.pred_threshold or 1.0, dtype=np.float32)
        nov_t = np.full(n, self.novelty_threshold or 1.0, dtype=np.float32)
        if groups is not None and len(groups) == n:
            for g, v in self.pred_threshold_by_group.items():
                pred_t[groups == g] = v
            for g, v in self.novelty_threshold_by_group.items():
                nov_t[groups == g] = v
        return np.maximum(pred_t, 1e-6), np.maximum(nov_t, 1e-6)

    def _combine(self, pred: np.ndarray, novelty: np.ndarray,
                 groups: Optional[np.ndarray] = None) -> np.ndarray:
        """Combine the two scores into one "times over threshold" number.

        Each score is divided by its own calibrated threshold, so 1.0 always
        means "exactly at the alert line" no matter which score fired. Before
        calibration (during fit) the raw scores are used.
        """
        if self.pred_threshold is None or self.novelty_threshold is None:
            raw_pred, raw_nov = pred, novelty
        else:
            pred_t, nov_t = self._thresholds_for(groups, len(pred))
            raw_pred = pred / pred_t
            raw_nov = novelty / nov_t
        how = self.cfg.score_combine
        if how == "pred":
            return raw_pred
        if how == "novelty":
            return raw_nov
        if how == "mean":
            return (raw_pred + raw_nov) / 2.0
        return np.maximum(raw_pred, raw_nov)

    def novelty_for_rows(self, rows: np.ndarray) -> np.ndarray:
        """Novelty of given template rows (used for lines without history)."""
        if len(rows) == 0:
            return np.zeros(0, dtype=np.float32)
        uniq, inverse = np.unique(rows, return_inverse=True)
        return self.bank.novelty(self.norm_vectors[uniq])[inverse]

    def novelty_score_for_rows(self, rows: np.ndarray,
                               groups: Optional[np.ndarray] = None) -> np.ndarray:
        """The same, scaled by the novelty threshold (so 1.0 = alert line)."""
        nov = self.novelty_for_rows(rows)
        if self.novelty_threshold is None:
            return nov
        _, nov_t = self._thresholds_for(groups, len(nov))
        return nov / nov_t

    # -- adaptation -------------------------------------------------
    def adapt(self, seqs: SequenceSet, timestamp=None, verbose: bool = False) -> dict:
        """Learn a change: train ONLY the adapter, with replay mixed in."""
        if len(seqs) == 0:
            return {"adapted": False, "reason": "no sequences"}

        replay_X, replay_y = self.replay.sample(len(seqs))
        if len(replay_X):
            X = np.vstack([seqs.X, replay_X])
            y = np.concatenate([seqs.y, replay_y])
        else:
            X, y = seqs.X, seqs.y

        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=self.cfg.lr)
        rng = np.random.default_rng(self.cfg.seed + self.n_adaptations)
        self.model.train()
        losses = []
        for _ in range(self.cfg.adapt_epochs):
            order = rng.permutation(len(X))
            total = 0.0
            for i in range(0, len(X), self.cfg.batch_size):
                pick = order[i : i + self.cfg.batch_size]
                pred = self.model(self._vec(X[pick]))
                loss = (1 - self._cosine(pred, self._vec(y[pick]))).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss) * len(pick)
            losses.append(total / len(X))

        # The new pattern now counts as normal: remember it and replay it.
        added = self.bank.add(self.norm_vectors[np.unique(seqs.y)])
        self.replay.add(seqs.X, seqs.y)
        self.known_templates.update(np.unique(seqs.y).tolist())
        self.n_adaptations += 1
        self.adaptation_times.append(timestamp)
        if verbose:
            print(f"  [{self.name}] adaptation {self.n_adaptations} at {timestamp}, "
                  f"loss {losses[0]:.4f} -> {losses[-1]:.4f}, {added} vectors added")
        return {
            "adapted": True,
            "loss_before": losses[0],
            "loss_after": losses[-1],
            "sequences": len(seqs),
            "replayed": len(replay_X),
            "bank_added": added,
            "bank_size": len(self.bank),
        }
