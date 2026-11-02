"""Tests for the three dataset loaders and their shared schema."""

import pandas as pd
import pytest

from src.loaders import SCHEMA, dataset_info, load_dataset, match_source, compile_log_sources, summarize
from src.utils import load_config, project_path


def _available(name: str, cfg: dict) -> bool:
    """Skip a test when that dataset has not been downloaded yet."""
    ds = cfg["datasets"][name]
    if name == "ait":
        return project_path(cfg["paths"]["raw"], ds["testbed_dir"]).exists()
    return project_path(cfg["paths"]["raw"], ds["log_file"]).exists()


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize("name", ["bgl", "hdfs", "ait"])
def test_loader_returns_the_shared_schema(name, cfg):
    if not _available(name, cfg):
        pytest.skip(f"{name} not downloaded")
    df = load_dataset(name, cfg, demo_mode=True)
    assert not df.empty
    # Every loader must produce the same columns, in the same order.
    assert list(df.columns)[: len(SCHEMA)] == SCHEMA
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["label"].isin([-1, 0, 1]).all()
    assert (df["dataset"] == name).all()
    assert df["timestamp"].is_monotonic_increasing  # sorted by time
    assert df["message"].str.len().gt(0).all()


def test_bgl_label_convention(cfg):
    if not _available("bgl", cfg):
        pytest.skip("BGL not downloaded")
    df = load_dataset("bgl", cfg, demo_mode=False)
    # A leading "-" means normal; anything else is an alert category.
    normals = df[df["label"] == 0]
    anomalies = df[df["label"] == 1]
    assert len(normals) > 0 and len(anomalies) > 0
    assert normals["raw"].str.startswith("- ").all()
    assert not anomalies["raw"].str.startswith("- ").any()


def test_bgl_midplane_grouping_gives_usable_sequences(cfg):
    if not _available("bgl", cfg):
        pytest.skip("BGL not downloaded")
    df = load_dataset("bgl", cfg, demo_mode=False)
    if cfg["datasets"]["bgl"].get("host_granularity") != "midplane":
        pytest.skip("not configured for midplane granularity")
    # The detector needs several logs per host to form a window.
    assert df.groupby("host").size().mean() > 5
    # Real machines look like "R02-M1"; the only exceptions are BGL's own
    # "NULL"/"UNKNOWN_LOCATION" placeholders, which are flagged separately
    # so they cannot inflate the spread score.
    real = df[df["host_type"] == cfg["datasets"]["bgl"]["midplane_host_type"]]
    assert real["host"].str.match(r"^R\d+-M\d+$").all()
    placeholders = df[df["host_type"] == cfg["datasets"]["bgl"]["unknown_host_type"]]
    assert set(placeholders["host"]) <= {"NULL", "UNKNOWN_LOCATION", "-"}


def test_hdfs_spread_check_is_disabled(cfg):
    # HDFS has no host column, so the spread part of the trust score
    # must be reported as unavailable rather than silently faked.
    assert dataset_info("hdfs", cfg)["spread_supported"] is False
    assert dataset_info("bgl", cfg)["spread_supported"] is True


def test_hdfs_labels_come_from_block_ids(cfg):
    if not _available("hdfs", cfg):
        pytest.skip("HDFS not downloaded")
    df = load_dataset("hdfs", cfg, demo_mode=False)
    assert "block_id" in df.columns
    # Every line of one block must carry that block's label.
    with_block = df[df["block_id"] != ""]
    per_block = with_block.groupby("block_id")["label"].nunique()
    assert (per_block == 1).all()


def test_demo_mode_limits_the_row_count(cfg):
    if not _available("bgl", cfg):
        pytest.skip("BGL not downloaded")
    small = load_dataset("bgl", cfg, demo_mode=True)
    assert len(small) <= cfg["demo"]["max_lines"]


def test_summarize_computes_everything_from_the_data(cfg):
    if not _available("bgl", cfg):
        pytest.skip("BGL not downloaded")
    df = load_dataset("bgl", cfg, demo_mode=False)
    s = summarize(df)
    assert s["lines"] == len(df)
    assert s["attack_lines"] == int((df["label"] == 1).sum())
    assert 0 <= s["attack_pct"] <= 100


def test_log_source_patterns_match_real_ait_names(cfg):
    compiled = compile_log_sources(cfg["datasets"]["ait"]["log_sources"])
    cases = {
        "intranet_server/logs/auth.log": "auth",
        "cloud_share/logs/syslog.4": "syslog",
        "intranet_server/logs/apache2/intranet.smith.example.com-access.log.2": "apache_access",
        "mail/logs/horde/horde-error.log": "apache_error",
        "inet-firewall/logs/dnsmasq.log": "dnsmasq",
        "vpn/logs/openvpn.log": "openvpn",
        "internal_share/logs/audit/audit.log": "audit",
        "mail/logs/mail.log.1": "mail",
        "inet-firewall/logs/suricata/eve.json": None,     # must NOT be picked up
        "vpn/logs/suricata/log.pcap.1642684648": None,    # must NOT be picked up
    }
    for path, expected in cases.items():
        assert match_source(path, compiled) == expected, path
