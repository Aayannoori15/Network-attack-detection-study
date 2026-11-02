"""Page 2 - Approach: the detector we use, end to end."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.common import DATASETS
from src.detect import FEATURE_LABELS, FEATURES, ShapeDetector, measure

FLOW = """
digraph flow {
  rankdir=LR;
  graph [bgcolor="transparent", pad=0.2, nodesep=0.3, ranksep=0.45];
  node  [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10,
         color="#44546a", fillcolor="#eef2f7", penwidth=1.1, height=0.5];
  edge  [color="#7f8c99", penwidth=1.0, arrowsize=0.7];
  raw   [label="raw log line"];
  meas  [label="8 shape\\nmeasurements", fillcolor="#fdf0e0", color="#c08a3e"];
  dev   [label="distance from\\nnormal (IQRs)", fillcolor="#fdf0e0", color="#c08a3e"];
  score [label="score =\\nworst of the 8"];
  alarm [label="above cut-off?\\nALARM", fillcolor="#fbeaea", color="#b85c5c"];
  raw -> meas -> dev -> score -> alarm;
}
"""


@st.cache_resource(show_spinner="Learning what normal looks like ...")
def _fitted(dataset: str, demo: bool, _cfg: dict):
    from src.loaders import load_dataset
    from src.tune import three_way_split

    df = load_dataset(dataset, _cfg, demo_mode=demo)
    train, _, test, _, _ = three_way_split(df)
    det = ShapeDetector(alert_fraction=0.20).fit(train[train["label"] == 0]["message"])
    return det, test


def render(cfg: dict) -> None:
    st.title("Approach")
    st.markdown(
        "The detector measures the **shape of the text**, not its meaning. "
        "No template cleaning, no sentence embeddings, no neural network, and "
        "nothing to train — just eight numbers per line compared against what "
        "was normal."
    )
    st.graphviz_chart(FLOW, use_container_width=True)

    label = st.radio("Dataset", list(DATASETS), horizontal=True)
    name = DATASETS[label]
    try:
        det, test = _fitted(name, bool(cfg["demo_mode"]), cfg)
    except Exception as exc:
        st.error(f"Could not load {name.upper()}: {exc}")
        return

    # ---------------- step 1 ----------------
    st.divider()
    st.subheader("1 · Measure the raw line")
    st.caption("Eight numbers, computed straight from the text as written.")
    st.dataframe(
        pd.DataFrame({"measurement": [FEATURE_LABELS[f] for f in FEATURES]}),
        use_container_width=True, hide_index=True, height=180)

    # ---------------- step 2 ----------------
    st.divider()
    st.subheader("2 · Learn what normal looks like")
    st.markdown(
        "From the training logs only. For each measurement we keep two numbers:\n"
        "- **median** — the middle value when all lines are sorted\n"
        "- **IQR** (interquartile range) — the width of the middle half of the data, "
        "i.e. 75th percentile minus 25th percentile"
    )
    prof = pd.DataFrame(det.normal_profile(), columns=["measurement", "median", "IQR"])
    prof["measurement"] = prof["measurement"].map(FEATURE_LABELS)
    st.dataframe(prof.round(2), use_container_width=True, hide_index=True)
    st.info(
        "**Why median and IQR, not average and standard deviation?** An average is "
        "dragged upward by a handful of extreme lines — which is exactly what an "
        "attacker supplies. A median cannot be moved without supplying more than "
        "half the data. This single choice is why the detector resists poisoning "
        "(page 5).", icon="💡")

    # ---------------- step 3 ----------------
    st.divider()
    st.subheader("3 · Score a line")
    st.markdown(
        "Each measurement becomes **how many IQRs away from the median** it is. "
        "The line's score is the **worst** of the eight — one thing badly wrong "
        "is enough."
    )
    st.latex(r"\text{score} = \max_{i=1..8}\ \frac{|\,x_i - \text{median}_i\,|}{\text{IQR}_i}")

    attacks = test[test["label"] == 1]
    normals = test[test["label"] == 0]
    pick = st.radio("Try it on", ["an attack line", "a normal line"], horizontal=True)
    pool = attacks if pick == "an attack line" and len(attacks) else normals
    if pool.empty:
        st.info("No lines of that kind in the test period.")
        return
    idx = st.slider("which line", 0, min(len(pool), 40) - 1, 0)
    row = pool.iloc[idx]
    exp = det.explain(row["message"])

    st.code(row["message"][:300], language=None)
    table = pd.DataFrame(exp.per_feature,
                         columns=["measurement", "this line", "median", "IQR", "IQRs away"])
    table["measurement"] = table["measurement"].map(FEATURE_LABELS)
    worst = FEATURE_LABELS[exp.worst_feature]

    def _hi(r):
        return ["background-color: rgba(192,80,77,0.22)" if r["measurement"] == worst
                else "" for _ in r]

    st.dataframe(table.round(2).style.apply(_hi, axis=1),
                 use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Score", f"{exp.score:.2f}", help=f"driven by: {worst}")
    c2.metric("Cut-off", f"{exp.threshold:.2f}")
    c3.metric("Verdict", "ALARM" if exp.alarm else "quiet",
              delta="attack" if row["label"] == 1 else "normal", delta_color="off")

    # ---------------- step 4 ----------------
    st.divider()
    st.subheader("4 · Where the cut-off goes")
    st.markdown(
        "The cut-off is **not an average** — an average sits in the middle of "
        "normal traffic, so half of all normal logs would alarm. It is chosen so "
        "that a fixed small share of *known-normal training lines* sits above it. "
        "Which share is decided on a separate validation slice, never on the data "
        "being reported."
    )
    train_scores = det.score(
        _fitted(name, bool(cfg["demo_mode"]), cfg)[1]["message"])
    counts, edges = np.histogram(det.score(normals["message"]), bins=50)
    centres = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure(go.Bar(
        x=centres, y=counts,
        marker_color=["#c0504d" if c > det.threshold else "#9db9cc" for c in centres],
        hovertemplate="score %{x:.2f}<br>%{y:,} lines<extra></extra>"))
    fig.add_vline(x=det.threshold, line=dict(color="#333", dash="dash", width=2))
    fig.update_layout(height=240, margin=dict(l=0, r=0, t=24, b=0), bargap=0.02,
                      xaxis_title="score of a normal line", yaxis_title="lines",
                      title=dict(text="red = would alarm (false alarms)", x=0,
                                 font=dict(size=12)))
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Cut-off **{det.threshold:.2f}**, chosen to alarm on about "
        f"{det.alert_fraction:.0%} of normal training traffic."
    )

    st.divider()
    st.subheader("How it is measured")
    st.markdown(
        """
| | |
|---|---|
| **Split** | By time, **never at random**. Training comes from the first part of the timeline, testing from the later part, so a model can never see the future. |
| **Training data** | **Normal lines only** — the premise of anomaly detection is that nobody has labelled today's logs. |
| **Tuning** | A separate **validation** slice sits between train and test. The alarm fraction is chosen there, then reported once on test, which never influenced the choice. |
| **Headline metric** | **PR-AUC** and **best-F1**, because attacks are rare and a single cut-off can hide a good scorer. Plain F1 at the chosen cut-off is reported alongside. |
        """
    )
