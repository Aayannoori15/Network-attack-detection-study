"""Streamlit demo: log anomaly detection, four pages.

    streamlit run app/streamlit_app.py

  1 Data        what the logs look like
  2 Approach    how a log line becomes a score
  3 Training    what was trained, on what, and how it is measured
  4 Comparison  which model wins, and where
  5 Robustness  can the detector be tricked into learning an attack?
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app import (  # noqa: E402
    page_approach,
    page_comparison,
    page_data,
    page_robustness,
    page_training,
)
from src.utils import load_config, set_seed  # noqa: E402

st.set_page_config(page_title="Log Anomaly Detection", page_icon="📊",
                   layout="wide", initial_sidebar_state="expanded")

PAGES = {
    "1 · Data": page_data.render,
    "2 · Approach": page_approach.render,
    "3 · Training": page_training.render,
    "4 · Comparison": page_comparison.render,
    "5 · Robustness": page_robustness.render,
}


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    with st.sidebar:
        st.title("Log Anomaly Detection")
        st.caption("Comparing detection models on real system logs")
        st.divider()
        choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
        st.divider()
        st.caption(f"seed {cfg['seed']} · demo mode "
                   f"{'on' if cfg.get('demo_mode') else 'off'}")
    PAGES[choice](cfg)


if __name__ == "__main__":
    main()
