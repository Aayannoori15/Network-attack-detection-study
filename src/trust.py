"""Step 5 and 7: the trust score - our defense.

Before adapting to a change, ask whether the change behaves like a real
software update. Three checks, combined into one number:

  persistence  fraction of the last K windows where drift was high.
               A real rollout does not come and go.
  similarity   average best-match cosine similarity of the new messages
               to the memory bank of known-normal logs. A real update
               renames things; it does not invent an alien language.
  spread       share of the hosts of THIS HOST TYPE that show the new
               pattern. This is the check an attacker cannot satisfy:
               an update is pushed to a whole class of machines, while a
               foothold covers one or two.

    trust = w1*persistence + w2*similarity + w3*spread

  trust > 0.7  -> adapt
  trust < 0.3  -> alert
  otherwise    -> ask an analyst

Detector B (the vulnerable baseline) uses the SAME formula with the
spread term removed and the remaining weights renormalised, so B and C
differ in exactly one thing: whether spread is taken into account.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

ADAPT = "adapt"
ASK = "ask_analyst"
ALERT = "alert"
RATE_LIMITED = "rate_limited"


@dataclass
class TrustInputs:
    """The three checks for one candidate adaptation, plus their evidence."""

    window_id: int
    timestamp: pd.Timestamp
    persistence: float
    similarity: float
    spread: float
    spread_available: bool
    dominant_host_type: Optional[str]
    hosts_with_pattern: int
    hosts_of_type: int
    n_new_templates: int
    n_new_lines: int
    examples_before: List[str] = field(default_factory=list)
    examples_after: List[str] = field(default_factory=list)


@dataclass
class TrustDecision:
    """What a detector decided for one window, and why."""

    detector: str
    window_id: int
    timestamp: pd.Timestamp
    persistence: float
    similarity: float
    spread: float
    spread_used: bool
    trust: float
    decision: str
    reason: str
    dominant_host_type: Optional[str] = None
    hosts_with_pattern: int = 0
    hosts_of_type: int = 0
    n_new_templates: int = 0
    n_new_lines: int = 0
    examples_before: List[str] = field(default_factory=list)
    examples_after: List[str] = field(default_factory=list)

    def to_row(self) -> dict:
        row = asdict(self)
        row["examples_before"] = " || ".join(self.examples_before[:3])
        row["examples_after"] = " || ".join(self.examples_after[:3])
        return row


# ----------------------------------------------------------------------
# The three checks
# ----------------------------------------------------------------------
def similarity_check(bank, vectors: np.ndarray) -> float:
    """Average best-match cosine similarity of new messages to known normal."""
    if len(vectors) == 0 or len(bank) == 0:
        return 0.0
    return float(np.mean(bank.best_similarity(vectors)))


def spread_check(
    window_df: pd.DataFrame,
    new_rows: set,
    fleet_sizes: dict,
    min_hosts: int = 2,
) -> dict:
    """What share of the hosts of one type show the new pattern?

    `fleet_sizes` maps host_type -> how many hosts of that type we have
    actually HEARD FROM recently (the active fleet). A host that logged
    nothing in the period cannot show a new pattern, so counting it in the
    denominator would make every change look narrow and no update would
    ever be trusted. The caller computes this over a lookback of the last
    K windows rather than a single window, so the number is stable.
    """
    if not new_rows or window_df.empty:
        return {
            "spread": 0.0, "available": False, "host_type": None,
            "hosts_with_pattern": 0, "hosts_of_type": 0, "n_new_lines": 0,
        }

    new_lines = window_df[window_df["emb_row"].isin(new_rows)]
    if new_lines.empty:
        return {
            "spread": 0.0, "available": False, "host_type": None,
            "hosts_with_pattern": 0, "hosts_of_type": 0, "n_new_lines": 0,
        }

    # The host type carrying most of the change is the one being judged.
    dominant = new_lines["host_type"].value_counts().idxmax()
    of_type = new_lines[new_lines["host_type"] == dominant]
    hosts_with = int(of_type["host"].nunique())
    fleet = int(fleet_sizes.get(dominant, 0))

    available = fleet >= int(min_hosts)
    spread = (hosts_with / fleet) if fleet else 0.0
    return {
        "spread": float(spread),
        "available": available,
        "host_type": str(dominant),
        "hosts_with_pattern": hosts_with,
        "hosts_of_type": fleet,
        "n_new_lines": int(len(new_lines)),
    }


# ----------------------------------------------------------------------
# Putting it together
# ----------------------------------------------------------------------
def trust_score(
    persistence: float,
    similarity: float,
    spread: float,
    weights: dict,
    use_spread: bool = True,
) -> float:
    """Weighted average of the checks.

    When spread is not used - detector B always, and any detector on a
    dataset without a host field (HDFS) - its weight is removed and the
    other two are renormalised, so the score stays on a 0-1 scale.
    """
    wp = float(weights.get("persistence", 1 / 3))
    ws = float(weights.get("similarity", 1 / 3))
    wd = float(weights.get("spread", 1 / 3))
    if not use_spread:
        total = wp + ws
        if total <= 0:
            return 0.0
        return float((wp * persistence + ws * similarity) / total)
    total = wp + ws + wd
    return float((wp * persistence + ws * similarity + wd * spread) / total)


def decide(trust: float, adapt_threshold: float, alert_threshold: float) -> str:
    if trust > adapt_threshold:
        return ADAPT
    if trust < alert_threshold:
        return ALERT
    return ASK


class TrustPolicy:
    """Makes and records the adapt / alert / ask decision for a detector."""

    def __init__(
        self,
        cfg: dict,
        detector_name: str,
        use_spread: bool = True,
        spread_supported: bool = True,
        use_rate_limit: bool = True,
    ):
        trust_cfg = cfg["trust"]
        self.weights = trust_cfg["weights"]
        self.adapt_threshold = float(trust_cfg["adapt_threshold"])
        self.alert_threshold = float(trust_cfg["alert_threshold"])
        self.persistence_k = int(trust_cfg["persistence_k"])
        self.spread_min_hosts = int(trust_cfg["spread_min_hosts"])
        self.rate_limit = pd.Timedelta(hours=float(trust_cfg["rate_limit_hours"]))
        self.detector_name = detector_name
        # Spread is only used when the detector wants it AND the dataset
        # actually has a host field (HDFS does not).
        self.use_spread = bool(use_spread and spread_supported)
        self.spread_supported = bool(spread_supported)
        # The rate limit belongs to our defense; the naive baseline has none.
        self.use_rate_limit = bool(use_rate_limit)
        self.last_adaptation: Optional[pd.Timestamp] = None
        self.decisions: List[TrustDecision] = []

    def evaluate(self, inputs: TrustInputs) -> TrustDecision:
        """Score one candidate adaptation and record the decision."""
        spread = inputs.spread
        use_spread = self.use_spread and inputs.spread_available
        trust = trust_score(
            inputs.persistence, inputs.similarity, spread, self.weights, use_spread
        )
        decision = decide(trust, self.adapt_threshold, self.alert_threshold)

        if not self.use_spread:
            reason = "spread check disabled for this detector"
        elif not inputs.spread_available:
            reason = (
                f"spread not usable: host type "
                f"{inputs.dominant_host_type!r} has only {inputs.hosts_of_type} host(s)"
            )
        else:
            reason = (
                f"{inputs.hosts_with_pattern}/{inputs.hosts_of_type} "
                f"{inputs.dominant_host_type} hosts show the new pattern"
            )

        # Rate limit: never adapt more often than once per X hours.
        if decision == ADAPT and self.use_rate_limit and self.last_adaptation is not None:
            if inputs.timestamp - self.last_adaptation < self.rate_limit:
                decision = RATE_LIMITED
                reason = (
                    f"rate limited - last adaptation was "
                    f"{inputs.timestamp - self.last_adaptation} ago "
                    f"(limit {self.rate_limit})"
                )

        record = TrustDecision(
            detector=self.detector_name,
            window_id=inputs.window_id,
            timestamp=inputs.timestamp,
            persistence=round(float(inputs.persistence), 4),
            similarity=round(float(inputs.similarity), 4),
            spread=round(float(spread), 4),
            spread_used=use_spread,
            trust=round(float(trust), 4),
            decision=decision,
            reason=reason,
            dominant_host_type=inputs.dominant_host_type,
            hosts_with_pattern=inputs.hosts_with_pattern,
            hosts_of_type=inputs.hosts_of_type,
            n_new_templates=inputs.n_new_templates,
            n_new_lines=inputs.n_new_lines,
            examples_before=inputs.examples_before,
            examples_after=inputs.examples_after,
        )
        self.decisions.append(record)
        if decision == ADAPT:
            self.last_adaptation = inputs.timestamp
        return record

    def frame(self) -> pd.DataFrame:
        if not self.decisions:
            return pd.DataFrame()
        return pd.DataFrame([d.to_row() for d in self.decisions])
