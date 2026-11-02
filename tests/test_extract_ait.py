"""End-to-end test of the selective AIT extraction, on a fake archive.

The real russellmitchell.zip is 6.6 GB, so the test builds a tiny zip with
the same folder layout and checks the three things that can silently ruin
the experiment:
  1. packet captures and unused logs are not extracted,
  2. every extracted log is checked against a label file,
  3. trimming to the simulation window renumbers the labels, so the
     ground truth still points at the same log lines afterwards.
"""

import json

import pytest

from scripts.extract_ait import (
    classify,
    common_prefix,
    extract_selected,
    find_sim_times,
    plan_extraction,
    trim_to_sim_time,
    verify_labels,
)
from tests.make_fake_ait_zip import make_fake_ait_zip


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    """Extract the fake archive once and reuse it across tests."""
    import zipfile

    tmp = tmp_path_factory.mktemp("ait")
    zip_path = make_fake_ait_zip(tmp / "fake_ait.zip")
    out_dir = tmp / "out"
    with zipfile.ZipFile(zip_path) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        selected, _ = plan_extraction(infos, 200 * 1024**2)
        prefix = common_prefix(selected)
        extract_selected(zf, selected, out_dir, prefix)
    return out_dir


def test_classify_keeps_logs_labels_configs_and_skips_captures():
    assert classify("russellmitchell/gather/mail/logs/auth.log")[0] == "log"
    assert classify("russellmitchell/gather/vpn/logs/openvpn.log")[0] == "log"
    assert classify("russellmitchell/labels/mail/logs/auth.log")[0] == "label"
    assert classify("russellmitchell/dataset.yaml")[0] == "config"
    # The things that make the archive huge must all be rejected.
    assert classify("russellmitchell/gather/vpn/logs/suricata/log.pcap")[0] is None
    assert classify("russellmitchell/gather/vpn/logs/suricata/eve.json")[0] is None
    assert classify("russellmitchell/gather/x/logs/audit/audit.rules")[0] is None
    assert classify("russellmitchell/environment/model/templates.yml")[0] is None
    assert classify("russellmitchell/gather/x/logs/")[0] is None


def test_the_archive_prefix_is_stripped(extracted):
    # Output must be <out>/gather, not <out>/russellmitchell/gather.
    assert (extracted / "gather").is_dir()
    assert (extracted / "labels").is_dir()
    assert not (extracted / "russellmitchell").exists()


def test_only_the_wanted_files_landed_on_disk(extracted):
    names = sorted(p.name for p in extracted.rglob("*") if p.is_file())
    assert "auth.log" in names
    assert "syslog" in names
    assert "audit.log" in names
    assert "traffic.pcap" not in names       # packet capture skipped
    assert "eve.json" not in names           # suricata json skipped
    assert "audit.rules" not in names        # a config, not a log
    assert "some_rule.yml" not in names


def test_verification_reports_logs_without_labels(extracted):
    report = verify_labels(extracted)
    # Every extracted log is checked; the fake archive ships labels for
    # two of them, which mirrors the real dataset (labels only exist for
    # the files the attack simulation touched).
    n_logs = sum(1 for p in (extracted / "gather").rglob("*") if p.is_file())
    assert report["checked"] == n_logs
    assert report["matched"] == 2
    assert len(report["missing"]) == n_logs - 2


def test_sim_times_are_read_from_dataset_yaml(extracted):
    start, end, path = find_sim_times(extracted)
    assert str(start).startswith("2022-01-21")
    assert str(end).startswith("2022-01-22")
    assert path is not None


def test_trimming_renumbers_labels_so_ground_truth_still_matches(extracted):
    auth = extracted / "gather/intranet_server/logs/auth.log"
    label_file = extracted / "labels/intranet_server/logs/auth.log"

    # Before: line 9 is the attack line, lines 1-2 are outside the window.
    before = auth.read_text().splitlines()
    labs_before = [json.loads(l) for l in label_file.read_text().splitlines()]
    attack_text = before[9 - 1]
    assert "Failed password" in attack_text
    assert {e["line"] for e in labs_before} == {1, 9}

    start, end, _ = find_sim_times(extracted)
    stats = trim_to_sim_time(extracted, start, end)
    assert stats["lines_removed"] == 4      # 2 in each of the two auth.log files

    # After: the label must point at the SAME TEXT, at its new line number.
    after = auth.read_text().splitlines()
    labs_after = [json.loads(l) for l in label_file.read_text().splitlines()]
    assert len(labs_after) == 1             # the label on a removed line is gone
    new_line = labs_after[0]["line"]
    assert after[new_line - 1] == attack_text
    assert labs_after[0]["labels"] == ["attacker_ssh_bruteforce"]
    # And nothing inside the window was thrown away.
    assert all("Jan 20" not in line for line in after)


def test_loader_reads_the_extracted_folder_with_correct_labels(extracted):
    from src.loaders import load_ait
    from src.utils import load_config

    cfg = load_config()
    cfg["paths"]["raw"] = str(extracted.parent)
    cfg["datasets"]["ait"]["testbed_dir"] = extracted.name
    df = load_ait(cfg)

    assert len(df) > 0
    assert df["host_type"].nunique() >= 3
    # The su/ssh attack line must come back labelled as an attack.
    attacks = df[df["label"] == 1]
    assert len(attacks) >= 1
    assert attacks["message"].str.contains("Failed password").any()
    # Host types must come from the config rules.
    assert set(df["host_type"]) <= {"web_server", "mail_server", "firewall", "other"}
    # All four timestamp formats in the fixture must have been parsed, so
    # no line may be dropped for an unreadable time.
    assert df.attrs.get("unparsed_timestamps") == {}
    assert set(df["source"]) >= {"auth", "syslog", "apache_access", "apache_error", "audit"}
