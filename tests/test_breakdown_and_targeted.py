"""Tests for the per-attack breakdown and the targeted-poisoning pool."""

import numpy as np
import pandas as pd

from src.attack_breakdown import composition, per_source_metrics
from src.robustness import attack_pool, poisoned_training_set


def _frame():
    return pd.DataFrame({
        "source": ["dnsmasq"] * 6 + ["apache_access"] * 4,
        "label":  [1, 1, 1, 0, 0, 0, 1, 1, 0, 0],
    })


def test_composition_counts_attacks_per_source():
    comp = composition({"test": _frame()})
    got = dict(zip(comp["source"], comp["attack_lines"]))
    assert got == {"dnsmasq": 3, "apache_access": 2}
    assert np.isclose(comp["share_of_split_attacks"].sum(), 1.0)


def test_per_source_metrics_uses_strict_threshold():
    part = _frame()
    # dnsmasq attacks score 5, apache attacks score 1, normals score 1.
    scores = np.where((part["label"] == 1) & (part["source"] == "dnsmasq"), 5.0, 1.0)
    rows = {r["source"]: r for r in per_source_metrics(part, scores, threshold=1.0)}
    assert rows["dnsmasq"]["recall"] == 1.0
    assert rows["apache_access"]["recall"] == 0.0      # 1.0 is not > 1.0
    assert rows["dnsmasq"]["roc_auc_vs_normal"] == 1.0
    assert rows["apache_access"]["roc_auc_vs_normal"] == 0.5


def test_attack_pool_untargeted_keeps_every_attack():
    pool = attack_pool(_frame(), None)
    assert len(pool) == 5 and (pool["label"] == 1).all()


def test_attack_pool_targeted_keeps_one_source():
    pool = attack_pool(_frame(), "dnsmasq")
    assert len(pool) == 3
    assert set(pool["source"]) == {"dnsmasq"}


def test_targeted_pool_reaches_high_poison_levels():
    clean = pd.DataFrame({"source": ["syslog"] * 100, "label": [0] * 100})
    pool = attack_pool(_frame(), "dnsmasq")
    data = poisoned_training_set(clean, pool, 0.75, seed=1)
    assert np.isclose((data["label"] == 1).mean(), 0.75)
    assert set(data.loc[data["label"] == 1, "source"]) == {"dnsmasq"}
