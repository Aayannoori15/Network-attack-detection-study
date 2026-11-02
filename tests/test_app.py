"""Smoke tests for the four-page UI.

AppTest runs the app in-process, so a crash on any page shows up here
rather than in front of an audience.
"""

import pytest
from streamlit.testing.v1 import AppTest

from src.utils import PROJECT_ROOT

APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")
PAGES = ["1 · Data", "2 · Approach", "3 · Training", "4 · Comparison",
         "5 · Robustness"]


def _run(page: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=600).run()
    assert not at.exception, [str(e) for e in at.exception]
    if page is not None:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_starts_on_the_data_page():
    at = _run()
    assert at.sidebar.radio[0].value == PAGES[0]
    assert at.title[0].value == "Data"


def test_sidebar_lists_every_page():
    at = _run()
    assert list(at.sidebar.radio[0].options) == PAGES


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = _run(page)
    assert at.title, f"{page} rendered no title"


def test_approach_page_explains_the_method():
    at = _run("2 · Approach")
    assert len(at.get("graphviz_chart")) == 1
    text = " ".join(str(m.value) for m in at.markdown).lower()
    # The honesty-critical parts of the protocol must be stated.
    for phrase in ["normal lines only", "never at random", "validation"]:
        assert phrase in text, f"approach page does not mention {phrase!r}"


def test_data_page_shows_dataset_facts():
    at = _run("1 · Data")
    if at.error:
        pytest.skip("dataset not downloaded")
    assert len(at.metric) >= 5
    assert len(at.get("plotly_chart")) >= 2


@pytest.mark.parametrize("page", ["3 · Training", "4 · Comparison", "5 · Robustness"])
def test_result_pages_prompt_when_no_benchmark_exists(page):
    """Without results these pages must explain how to produce them.

    Only a message that actually says results are missing triggers this -
    these pages also use st.info for ordinary commentary.
    """
    at = _run(page)
    missing = [i for i in at.info
               if "No " in str(i.value) and ("yet" in str(i.value)
                                             or "not" in str(i.value))]
    if not missing:
        return
    assert any("run_benchmark" in str(c.value) or "tune" in str(c.value)
               or "robustness" in str(c.value)
               for c in at.code), "should show the command to run"
