"""Tests for the detection pipeline: masking, embeddings, detector, drift,
simulators, trust score and metrics."""

import numpy as np
import pandas as pd
import pytest

from src.detector import Adapter, Detector, DetectorConfig, MemoryBank, ReplayBuffer, build_sequences
from src.drift import DriftMonitor, assign_windows, median_heuristic_gamma, mmd2
from src.embed import embed_templates
from src.evaluate import attack_absorption, classification_metrics, recovery_time
from src.preprocess import add_masked_column, mask_message, template_stats
from src.simulate import (
    add_extra_field,
    disguise,
    reorder_fields,
    reword,
    simulate_disguised_attack,
    simulate_drift,
)
from src.trust import ALERT, ADAPT, ASK, TrustInputs, TrustPolicy, decide, spread_check, trust_score
from src.utils import load_config


# ----------------------------------------------------------------------
# Masking
# ----------------------------------------------------------------------
def test_masking_replaces_the_variable_parts():
    masked = mask_message("Accepted password for jhall from 192.168.10.4 port 44321 ssh2")
    assert masked == "Accepted password for jhall from <IP> port <NUM> ssh2"
    assert "<PATH>" in mask_message("PWD=/var/www/site/index.php")
    assert "<HEX>" in mask_message("token 0xdeadbeef")


def test_block_ids_mask_to_one_template_whatever_their_sign():
    # Both must collapse to the same template, or HDFS would be full of
    # near-duplicate templates that differ only by a block number.
    assert mask_message("block blk_123 done") == mask_message("block blk_-456 done")


def test_masking_actually_compresses_the_data():
    df = pd.DataFrame({"message": [f"user {i} logged in from 10.0.0.{i}" for i in range(100)]})
    df = add_masked_column(df)
    stats = template_stats(df)
    assert stats["unique_raw_messages"] == 100
    assert stats["unique_templates"] == 1


# ----------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------
@pytest.mark.slow
def test_embeddings_are_cached_and_stored_as_float16():
    cfg = load_config()
    templates = ["session opened for user <NUM>", "connection closed by <IP>"]
    store = embed_templates(templates, cfg)
    assert store.vectors.dtype == np.float16        # half the disk of float32
    assert len(store) == 2
    assert store.dim == 384
    # Unit length, so a dot product is the cosine similarity.
    norms = np.linalg.norm(store.normalized(), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Same request again must hit the cache and give identical vectors.
    again = embed_templates(templates, cfg)
    assert np.array_equal(store.vectors, again.vectors)


# ----------------------------------------------------------------------
# Detector parts
# ----------------------------------------------------------------------
def test_memory_bank_absorbs_a_pattern():
    bank = MemoryBank(dim=3, max_size=10)
    vec = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    assert bank.novelty(vec)[0] == pytest.approx(1.0)   # empty bank: fully novel
    bank.add(vec)
    assert bank.novelty(vec)[0] == pytest.approx(0.0, abs=1e-6)   # now known


def test_memory_bank_respects_its_size_limit():
    bank = MemoryBank(dim=4, max_size=5)
    bank.add(np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32))
    assert len(bank) == 5


def test_replay_buffer_samples_without_exceeding_its_size():
    buf = ReplayBuffer(max_size=10)
    buf.add(np.arange(40).reshape(20, 2), np.arange(20))
    assert len(buf) == 10
    X, y = buf.sample(5)
    assert len(X) == 5 and len(y) == 5


def test_adapter_starts_as_an_identity():
    # Adaptation must not change anything until it is actually trained.
    import torch

    adapter = Adapter(dim=8, bottleneck=2)
    x = torch.randn(3, 8)
    assert torch.allclose(adapter(x), x)


def test_sequences_never_cross_hosts():
    df = pd.DataFrame({
        "group_key": ["h1"] * 15 + ["h2"] * 15,
        "emb_row": list(range(15)) + list(range(100, 115)),
    })
    seqs = build_sequences(df, window_size=10)
    assert len(seqs) == 10          # 5 per host
    for row in range(len(seqs)):
        context, target = seqs.X[row], seqs.y[row]
        # A window and its target must come from the same host's range.
        assert (context < 50).all() == (target < 50)


# ----------------------------------------------------------------------
# Drift monitor
# ----------------------------------------------------------------------
def test_mmd_is_near_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(0, 1, (120, 8)), rng.normal(0, 1, (120, 8)), rng.normal(4, 1, (120, 8))
    gamma = median_heuristic_gamma(a)
    assert mmd2(a, b, gamma) < 0.05
    assert mmd2(a, c, gamma) > 0.3


def test_drift_is_only_declared_after_several_windows():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, (100, 8))
    shifted = rng.normal(5, 1, (100, 8))
    monitor = DriftMonitor(reference=reference, threshold=0.05, consecutive_windows=3)
    flags = [monitor.update(shifted)["drift_detected"] for _ in range(4)]
    assert flags == [False, False, True, True]


def test_count_windows_for_sparse_timestamps():
    df = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=10, freq="30D")})
    by_count = assign_windows(df, mode="count", size=4)
    assert list(by_count) == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]


# ----------------------------------------------------------------------
# Simulators
# ----------------------------------------------------------------------
def test_drift_transforms_change_the_text_but_keep_it_readable():
    rng = np.random.default_rng(0)
    original = "Connection closed by 10.0.0.1"
    assert reword(original, rng) == "Session terminated by 10.0.0.1"
    assert add_extra_field(original, rng).startswith(original)
    assert reorder_fields("a=1 b=2", rng) != ""


def test_drift_only_touches_the_chosen_hosts_after_the_start_time():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=8, freq="h"),
        "host": ["h1", "h2"] * 4,
        "host_type": ["web"] * 8,
        "message": ["Connection closed by peer"] * 8,
        "label": [0] * 8,
    })
    result = simulate_drift(df, host_type="web", host_fraction=0.5,
                            start_time=pd.Timestamp("2022-01-01 04:00"), seed=1)
    out = result.df
    assert out["is_drifted"].sum() > 0
    # Nothing before the start time may change.
    early = out[out["timestamp"] < pd.Timestamp("2022-01-01 04:00")]
    assert not early["is_drifted"].any()
    assert (early["message"] == "Connection closed by peer").all()
    # Only the chosen hosts change.
    changed_hosts = set(out.loc[out["is_drifted"], "host"])
    assert changed_hosts == set(result.hosts)


def test_disguised_attack_is_persistent_few_hosts_and_labelled():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=60, freq="min"),
        "host": [f"h{i % 6}" for i in range(60)],
        "host_type": ["mail"] * 60,
        "source": ["auth"] * 60,
        "message": ["Accepted password for alice from 10.0.0.5 port 22 ssh2"] * 60,
        "label": [0] * 60,
        "group_key": [f"h{i % 6}" for i in range(60)],
        "raw": ["x"] * 60,
    })
    result = simulate_disguised_attack(df, host_type="mail", n_hosts=2,
                                       start_fraction=0.5, repeat_every_minutes=5, seed=1)
    injected = result.df[result.df["is_injected"]]
    assert len(injected) > 0
    assert (injected["label"] == 1).all()            # ground truth kept
    assert injected["host"].nunique() == 2           # only a foothold
    assert injected["timestamp"].nunique() > 2       # persistent over time
    # Persistent means a SMALL set of repeated messages, not fresh noise.
    assert injected["message"].nunique() <= 3
    assert all(m not in df["message"].values for m in injected["message"].unique())


def test_disguise_keeps_the_donor_wording():
    rng = np.random.default_rng(0)
    donor = "Accepted password for alice from 10.0.0.5 port 22 ssh2"
    out = disguise(donor, rng)
    assert "Accepted password" in out        # reuses the normal structure
    assert out != donor                      # but is not the same line


# ----------------------------------------------------------------------
# Trust score
# ----------------------------------------------------------------------
def test_spread_separates_a_fleet_rollout_from_a_foothold():
    window = pd.DataFrame({
        "emb_row": [1, 1, 1, 2],
        "host": ["h1", "h2", "h3", "h1"],
        "host_type": ["web"] * 4,
    })
    fleet = {"web": 4}
    rollout = spread_check(window, {1}, fleet, min_hosts=2)
    foothold = spread_check(window, {2}, fleet, min_hosts=2)
    assert rollout["spread"] == 0.75 and rollout["available"]
    assert foothold["spread"] == 0.25


def test_spread_is_unavailable_for_a_single_host_fleet():
    window = pd.DataFrame({"emb_row": [1], "host": ["only"], "host_type": ["x"]})
    out = spread_check(window, {1}, {"x": 1}, min_hosts=2)
    assert out["available"] is False


def test_the_disguised_attack_is_accepted_by_b_and_refused_by_c():
    """The central claim of the paper, as a test."""
    weights = load_config()["trust"]["weights"]
    persistence, similarity, spread = 1.0, 0.85, 0.10    # persistent, similar, narrow
    trust_b = trust_score(persistence, similarity, spread, weights, use_spread=False)
    trust_c = trust_score(persistence, similarity, spread, weights, use_spread=True)
    assert decide(trust_b, 0.7, 0.3) == ADAPT      # B is fooled
    assert decide(trust_c, 0.7, 0.3) != ADAPT      # C is not
    # A genuine fleet-wide update is still accepted by C.
    trust_update = trust_score(1.0, 0.85, 0.95, weights, use_spread=True)
    assert decide(trust_update, 0.7, 0.3) == ADAPT


def test_rate_limit_applies_to_c_but_not_to_b():
    cfg = load_config()
    inputs = dict(persistence=1.0, similarity=1.0, spread=1.0, spread_available=True,
                  dominant_host_type="web", hosts_with_pattern=9, hosts_of_type=10,
                  n_new_templates=1, n_new_lines=5)
    naive = TrustPolicy(cfg, "B", use_spread=False, use_rate_limit=False)
    ours = TrustPolicy(cfg, "C", use_spread=True, use_rate_limit=True)
    t0 = pd.Timestamp("2022-01-01 00:00")
    for policy, expected in [(naive, ADAPT), (ours, ADAPT)]:
        assert policy.evaluate(TrustInputs(window_id=0, timestamp=t0, **inputs)).decision == expected
    soon = t0 + pd.Timedelta(minutes=1)
    assert naive.evaluate(TrustInputs(window_id=1, timestamp=soon, **inputs)).decision == ADAPT
    assert ours.evaluate(TrustInputs(window_id=1, timestamp=soon, **inputs)).decision == "rate_limited"


def test_weights_are_renormalised_when_spread_is_dropped():
    weights = {"persistence": 0.3333, "similarity": 0.3333, "spread": 0.3334}
    # With both remaining checks at 1.0 the score must still be exactly 1.0.
    assert trust_score(1.0, 1.0, 0.0, weights, use_spread=False) == pytest.approx(1.0)


def test_low_everything_raises_an_alert():
    weights = load_config()["trust"]["weights"]
    assert decide(trust_score(0.1, 0.2, 0.1, weights), 0.7, 0.3) == ALERT


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def test_absorption_is_the_drop_in_detection_after_adapting():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=10, freq="h"),
        "is_injected": [True] * 10,
        "flag_static": [1] * 10,            # a static detector catches everything
        "flag_naive": [1] * 2 + [0] * 8,    # the adaptive one stops after adapting
        "label": [1] * 10,
    })
    adapted_at = pd.Timestamp("2022-01-01 02:00")
    out = attack_absorption(df, "flag_naive", adapted_at, static_flag_col="flag_static")
    assert out["detected_before"] == pytest.approx(1.0)
    assert out["detected_after"] == pytest.approx(0.0)
    assert out["absorption_rate"] == pytest.approx(1.0)   # fully absorbed
    assert out["absorption_vs_static"] == pytest.approx(0.8)

    # A detector that never adapts cannot absorb anything.
    never = attack_absorption(df, "flag_static", None, static_flag_col="flag_static")
    assert never["absorption_rate"] == pytest.approx(0.0)
    assert "never adapted" in never["note"]


def test_absorption_is_undefined_when_nothing_precedes_the_adaptation():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=4, freq="h"),
        "is_injected": [True] * 4, "flag_x": [0] * 4, "flag_static": [1] * 4,
        "label": [1] * 4,
    })
    out = attack_absorption(df, "flag_x", pd.Timestamp("2021-12-31"),
                            static_flag_col="flag_static")
    assert np.isnan(out["absorption_rate"])
    assert "undefined" in out["note"]


def test_metrics_ignore_unlabelled_lines():
    out = classification_metrics([1, 0, -1, -1], [1, 0, 1, 1])
    assert out["n"] == 2 and out["fp"] == 0


def test_recovery_time_is_none_when_it_never_recovers():
    frame = pd.DataFrame({"window_id": [0, 1, 2, 3], "fpr": [0.01, 0.01, 0.5, 0.5]})
    assert recovery_time(frame, drift_start_window=2)["recovery_windows"] is None
