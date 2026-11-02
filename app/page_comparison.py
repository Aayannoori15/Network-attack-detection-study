"""Page 4 - Comparison: which model wins, and where."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.common import (DATASETS, label, load_benchmark, load_per_source,
                        load_tuning, no_results_yet)

FAMILY_COLORS = {"counting": "#5b8db8", "classical ML": "#9b8ec4",
                 "lexical": "#d08c3c", "sequence": "#3f8f5c"}
OURS = "lexical_stats"


def render(cfg: dict) -> None:
    st.title("Comparison")
    label = st.radio("Dataset", list(DATASETS), horizontal=True)
    name = DATASETS[label]

    bench = load_benchmark(name)
    if bench is None:
        no_results_yet(name)
        return

    metric = st.radio(
        "Rank by", ["pr_auc", "best_f1", "roc_auc", "f1"], horizontal=True,
        format_func=lambda m: {"pr_auc": "PR-AUC", "best_f1": "best F1",
                               "roc_auc": "ROC-AUC", "f1": "F1 at threshold"}[m],
        help="PR-AUC is the fairest single number when attacks are rare. "
             "Best-F1 is the score a perfectly placed threshold would give.",
    )
    ranked = bench.sort_values(metric, ascending=False).reset_index(drop=True)

    # ---- headline ----
    best = ranked.iloc[0]
    tuned = load_tuning(name)
    chosen = None
    if tuned is not None and (tuned["model"] == "lexical_stats").any():
        chosen = tuned[tuned["model"] == "lexical_stats"].iloc[0]

    if chosen is not None:
        st.success(
            f"**The detector we use — shape measurements — scores "
            f"F1 {chosen['test_f1']:.3f}**, catching "
            f"{chosen['test_recall']*100:.0f}% of attacks. It needs no "
            f"embeddings, no masking and no training, and runs in about five "
            f"seconds. Everything below is what it is being compared against.",
            icon="✅")
    if best["model"] != "lexical_stats":
        st.info(
            f"On this dataset **{best['name']}** ranks top by "
            f"{metric.replace('_', '-').upper()} instead — see the table.",
            icon="ℹ️")

    # ---- the ranking ----
    st.subheader("Ranking")
    ranked = ranked.assign(
        name=np.where(ranked["model"] == OURS, "★ " + ranked["name"], ranked["name"]))
    fig = px.bar(ranked, x=metric, y="name", orientation="h", color="family",
                 color_discrete_map=FAMILY_COLORS,
                 labels={metric: metric.replace("_", "-").upper(), "name": ""},
                 text=ranked[metric].round(3))
    fig.update_traces(textposition="outside", textfont_size=11)
    fig.update_layout(height=max(260, 36 * len(ranked)),
                      margin=dict(l=0, r=40, t=6, b=0),
                      yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", y=1.08, x=0, title=None))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("★ marks the detector described on the Approach page.")

    # ---- what each extra component buys ----
    _component_section(name)

    # ---- the full table ----
    st.subheader("All metrics")
    cols = ["name", "family", "pr_auc", "roc_auc", "best_f1", "f1",
            "precision", "recall", "fpr", "fit_s"]
    table = ranked[[c for c in cols if c in ranked.columns]].rename(columns={
        "name": "model", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC",
        "best_f1": "best F1", "f1": "F1", "fpr": "false positive rate",
        "fit_s": "fit (s)"})
    st.dataframe(table.round(3), use_container_width=True, hide_index=True)

    with st.expander("What these columns mean"):
        st.markdown(
            """
- **PR-AUC** — quality of the score across every possible threshold, weighted
  for rare events. The fairest single number here.
- **ROC-AUC** — same idea but it flatters a detector when attacks are rare, so
  read it alongside PR-AUC rather than instead of it.
- **best F1** — what F1 would be if the threshold were placed perfectly. The
  gap between this and **F1** is threshold error, not model error.
- **F1 / precision / recall** — at the threshold actually chosen, from the
  training scores alone.
            """
        )

    # ---- threshold gap ----
    gap = ranked.assign(gap=ranked["best_f1"] - ranked["f1"]).sort_values("gap",
                                                                          ascending=False)
    if len(gap) and gap.iloc[0]["gap"] > 0.05:
        st.subheader("Threshold placement")
        st.caption(
            "A tall bar means the model separates attacks well but the chosen "
            "cut-off is in the wrong place — a tuning problem, not a model problem.")
        fig = go.Figure()
        fig.add_bar(x=gap["name"], y=gap["f1"], name="F1 at chosen threshold",
                    marker_color="#5b8db8")
        fig.add_bar(x=gap["name"], y=gap["gap"], name="lost to threshold placement",
                    marker_color="#e0c088")
        fig.update_layout(barmode="stack", height=300,
                          margin=dict(l=0, r=0, t=6, b=0),
                          yaxis_title="F1",
                          legend=dict(orientation="h", y=1.08, x=0, title=None))
        st.plotly_chart(fig, use_container_width=True)

    # ---- per log type ----
    per_src = load_per_source(name)
    if per_src is not None and not per_src.empty:
        st.subheader("Where each model wins")
        st.caption("Recall per log type — which attacks each model actually catches.")
        pick = st.multiselect(
            "Models", ranked["model"].tolist(),
            default=ranked["model"].head(4).tolist(),
            format_func=lambda m: ranked.loc[ranked["model"] == m, "name"].iloc[0])
        sub = per_src[per_src["model"].isin(pick) & (per_src["attacks"] > 0)]
        if sub.empty:
            st.info("No log type in the test period has labelled attacks.")
        else:
            sub = sub.assign(name=sub["model"].map(
                dict(zip(ranked["model"], ranked["name"]))))
            pivot = sub.pivot_table(index="source", columns="name",
                                    values="recall", aggfunc="first")
            fig = px.imshow(pivot, text_auto=".2f", aspect="auto",
                            color_continuous_scale="Blues", zmin=0, zmax=1,
                            labels=dict(color="recall"))
            fig.update_layout(height=max(240, 42 * len(pivot)),
                              margin=dict(l=0, r=0, t=6, b=0),
                              xaxis_title=None, yaxis_title=None)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                sub[["name", "source", "n", "attacks", "precision", "recall", "f1"]]
                .rename(columns={"name": "model", "n": "lines"}).round(3),
                use_container_width=True, hide_index=True, height=280)

    st.divider()
    st.download_button("Download this table as CSV",
                       table.to_csv(index=False).encode(),
                       file_name=f"comparison_{name}.csv", mime="text/csv")


# ----------------------------------------------------------------------
def _component_section(dataset: str) -> None:
    """Does the heavy machinery earn its cost on this dataset?"""
    import json

    from src.utils import project_path

    path = project_path("results", "ablation") / f"{dataset}.csv"
    if not path.exists():
        return
    ab = pd.read_csv(path)
    st.subheader("Does the extra machinery help?")
    st.caption(
        "Every model run twice: once with the real sentence embeddings, once "
        "with random vectors. A model whose score does not move never used the "
        "embeddings at all.")
    show = ab.copy()
    show["model"] = show["model"].map(lambda m: label(m))
    show = show.rename(columns={"f1_real": "F1 with embeddings",
                                "f1_random": "F1 with random vectors",
                                "gain": "gain from embeddings"})
    st.dataframe(show.round(3), use_container_width=True, hide_index=True)
