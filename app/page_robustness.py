"""Page 5 - Robustness: can the detector be tricked into learning an attack?"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.common import DATASETS, label
from src.utils import project_path

COLORS = {"lexical_stats": "#d08c3c", "novelty_knn": "#c0504d",
          "lexical_novelty": "#3f8f5c", "template_frequency": "#5b8db8",
          "sequence_lstm": "#9b8ec4"}


def _load(dataset: str) -> pd.DataFrame | None:
    path = project_path("results", "robustness") / f"{dataset}.csv"
    return pd.read_csv(path) if path.exists() else None


def render(cfg: dict) -> None:
    st.title("Robustness")
    st.markdown(
        "A detector that keeps learning has to accept recent traffic as the new "
        "normal. If an attacker gets their own activity into that traffic, the "
        "detector may **learn the attack as normal and stop reporting it**. "
        "This page measures how much of the data an attacker must supply before "
        "each method goes blind."
    )

    chosen = st.radio("Dataset", list(DATASETS), horizontal=True)
    name = DATASETS[chosen]
    frame = _load(name)
    if frame is None:
        st.info(f"No robustness run for **{name.upper()}** yet. From a terminal:",
                icon="ℹ️")
        st.code(f"python -m src.robustness --dataset {name}", language="bash")
        return

    seeds = sorted(frame["seed"].unique())
    st.caption(
        f"Each point is the average of {len(seeds)} run(s) with different random "
        f"seeds. Recall is measured on a held-out period the model never trained on."
    )

    agg = (frame.groupby(["model", "poison_target"])
           .agg(recall=("recall", "mean"), recall_sd=("recall", "std"),
                precision=("precision", "mean"))
           .reset_index())

    # ---- the headline chart ----
    st.subheader("How much of the attack is still caught")
    fig = go.Figure()
    for model, g in agg.groupby("model"):
        g = g.sort_values("poison_target")
        sd = g["recall_sd"].fillna(0).to_numpy() * 100
        fig.add_trace(go.Scatter(
            x=g["poison_target"] * 100, y=g["recall"] * 100,
            name=label(model), mode="lines+markers",
            line=dict(color=COLORS.get(model, "#888"), width=2),
            error_y=dict(type="data", array=sd, visible=bool(sd.any()),
                         thickness=1, width=3),
        ))
    fig.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="share of the learning data supplied by the attacker (%)",
        yaxis_title="attack still caught (%)", yaxis_range=[-3, 103],
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0, title=None))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "A flat line means the method cannot be tricked. A line that falls off "
        "early means a small amount of attacker traffic is enough to blind it."
    )

    # ---- the table ----
    st.subheader("The numbers")
    pivot = (agg.pivot(index="model", columns="poison_target", values="recall") * 100)
    pivot.columns = [f"{c:.0%} poisoned" for c in pivot.columns]
    pivot.index = [label(m) for m in pivot.index]
    st.dataframe(pivot.round(1), use_container_width=True)
    st.caption("Percentage of the attack still detected after learning on poisoned data.")

    # ---- breakdown point ----
    summary_path = project_path("results", "robustness") / f"{name}_summary.csv"
    if summary_path.exists():
        s = pd.read_csv(summary_path)
        st.subheader("Breaking point")
        st.caption("The attacker share at which a method loses more than half of "
                   "the detection it started with.")
        rows = []
        for _, r in s.iterrows():
            broke = r.get("breakdown_at")
            rows.append({
                "model": label(r["model"]),
                "catches when clean": f"{r['clean_recall']*100:.0f}%",
                "breaks at": "never, up to 90%" if pd.isna(broke) else f"{broke*100:.0f}% poisoned",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ---- why ----
    with st.expander("Why some methods resist and others do not"):
        st.markdown(
            """
It comes down to **what the method remembers**.

**Methods that remember specific things** — like a list of message types seen
before — are fragile. The attacker only has to get their message onto the list
*once*. After that it is permanently considered normal. One insertion is enough.

**Methods that track a normal range** — like "normal log lines are between 40
and 120 characters" — are much harder to shift. To move that range far enough
to cover the attack, the attacker cannot just appear once; they have to send so
much unusual traffic that **unusual becomes the new normal**. In practice that
means supplying the majority of all log traffic, at which point they already
control the system.

This is a property of the statistic itself, not of the attack. It suggests a
defence that needs no fleet of machines and no inventory: *choose a measure that
a minority cannot move.*
            """
        )
