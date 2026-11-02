"""The Colab notebook must stay in step with config.yaml and the script.

If the two selection rules ever disagree, the laptop run and the Colab run
would extract different files, which would quietly change the results.
"""

import ast
import json
from pathlib import Path

import pytest

from scripts.extract_ait import classify as script_classify
from src.utils import load_config

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab_extract_ait.ipynb"


@pytest.fixture(scope="module")
def notebook():
    return json.loads(NOTEBOOK.read_text())


@pytest.fixture(scope="module")
def notebook_namespace(notebook):
    """Run the notebook cell that defines the selection rules."""
    cell = next(
        "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code" and "LOG_SOURCES = {" in "".join(c["source"])
    )
    ns: dict = {}
    exec(cell, ns)  # noqa: S102 - this is the point of the test
    return ns


def test_every_code_cell_is_valid_python(notebook):
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        try:
            ast.parse(src)
        except SyntaxError as exc:
            pytest.fail(f"notebook cell {i} has a syntax error: {exc}")


def test_notebook_uses_the_same_patterns_as_config(notebook_namespace):
    ait = load_config()["datasets"]["ait"]
    assert notebook_namespace["LOG_SOURCES"] == ait["log_sources"]
    assert list(notebook_namespace["WANTED_CONFIGS"]) == ait["extract_config_files"]


def test_notebook_classifies_files_the_same_way_as_the_script(notebook_namespace):
    cases = [
        "russellmitchell/gather/mail/logs/auth.log",
        "russellmitchell/gather/vpn/logs/openvpn.log",
        "russellmitchell/gather/internal_share/logs/audit/audit.log",
        "russellmitchell/labels/mail/logs/auth.log",
        "russellmitchell/dataset.yaml",
        "russellmitchell/processing/config/servers.yaml",
        "russellmitchell/gather/vpn/logs/suricata/log.pcap",
        "russellmitchell/gather/vpn/logs/suricata/eve.json",
        "russellmitchell/gather/vpn/logs/suricata/log.pcap.1642684648",
        "russellmitchell/environment/model/templates.yml",
    ]
    for case in cases:
        assert notebook_namespace["classify"](case)[0] == script_classify(case)[0], case
