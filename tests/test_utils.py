"""Tests for the shared helpers (config, seeds, host types, disk checks)."""

import pytest

from src.utils import check_space, derive_host_type, free_space, human, load_config, set_seed


def test_config_has_the_sections_the_pipeline_needs():
    cfg = load_config()
    for key in ["seed", "datasets", "preprocess", "embed", "detector", "drift", "trust", "simulate"]:
        assert key in cfg, f"config.yaml is missing the '{key}' section"
    assert set(cfg["datasets"]) >= {"bgl", "hdfs", "ait"}


def test_trust_weights_sum_to_one():
    # The trust score is a weighted average, so the weights must sum to 1.
    w = load_config()["trust"]["weights"]
    assert abs(sum(w.values()) - 1.0) < 1e-6


def test_host_type_rules_use_first_match():
    rules = [{"pattern": "share", "type": "file_share"}, {"pattern": "mail", "type": "mail_server"}]
    assert derive_host_type("internal_share", rules) == "file_share"
    assert derive_host_type("davey_mail", rules) == "mail_server"
    assert derive_host_type("something_else", rules, default="other") == "other"
    assert derive_host_type("ANY-MAIL-01", rules) == "mail_server"  # case insensitive


def test_set_seed_is_reproducible():
    import numpy as np

    set_seed(42)
    a = np.random.rand(5)
    set_seed(42)
    assert np.allclose(a, np.random.rand(5))


def test_human_readable_sizes():
    assert human(0) == "0 B"
    assert human(1536) == "1.5 KB"
    assert human(2 * 1024**3) == "2.0 GB"


def test_check_space_refuses_an_impossible_request():
    # Asking for far more than the disk holds must raise, not continue.
    with pytest.raises(RuntimeError, match="STOP"):
        check_space(free_space() * 10, what="impossible download")


def test_check_space_allows_a_tiny_request():
    check_space(1024, what="tiny write")  # must not raise
