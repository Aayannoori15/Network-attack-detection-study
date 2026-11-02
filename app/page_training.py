"""Page 3 - Training: what was trained, on what, and how well it fits."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import streamlit as st

import numpy as np
import plotly.graph_objects as go

from app.common import DATASETS, load_benchmark, load_tuning, no_results_yet
from src.utils import project_path


def render(cfg: dict) -> None:
    st.title("Training")
    label = st.radio("Dataset", list(DATASETS), horizontal=True)
    name = DATASETS[label]

    bench = load_benchmark(name)
    if bench is None:
        no_results_yet(name)
        return

    meta_path = project_path("results", "benchmark") / f"{name}_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    split = meta.get("split", {})
    tmpl = meta.get("templates", {})

    st.subheader("The split")
    st.caption("Cut by wall-clock time, so no model ever sees the future.")
    c = st.columns(4)
    c[0].metric("Train lines", f"{split.get('train_lines', 0):,}",
                help="Only the normal ones are used for fitting")
    c[1].metric("Train attacks", f"{split.get('train_attacks', 0):,}",
                help="Present in the data but never used as a training signal")
    c[2].metric("Test lines", f"{split.get('test_lines', 0):,}")
    c[3].metric("Test attacks", f"{split.get('test_attacks', 0):,}",
                f"{split.get('test_attack_pct', 0):.1f}% of test", delta_color="off")
    if split.get("cut"):
        st.caption(f"Split point: **{split['cut']}**")

    if tmpl:
        st.divider()
        st.subheader("What the models actually see")
        c = st.columns(3)
        c[0].metric("Log lines", f"{tmpl.get('lines', 0):,}")
        c[1].metric("Unique templates", f"{tmpl.get('unique_templates', 0):,}",
                    help="Only these are embedded")
        c[2].metric("Compression", f"{tmpl.get('compression', 0):.1f}×",
                    help="Distinct raw messages per template")

    st.divider()
    st.subheader("Training cost")
    st.caption("All on a laptop CPU. Cheap models are not necessarily worse — "
               "see the comparison page.")
    cost = bench[["name", "fit_s", "score_s"]].copy()
    cost["total_s"] = cost["fit_s"] + cost["score_s"]
    cost = cost.sort_values("total_s")
    fig = px.bar(cost, x="total_s", y="name", orientation="h",
                 labels={"total_s": "seconds (fit + score)", "name": ""},
                 color_discrete_sequence=["#5b8db8"])
    fig.update_layout(height=max(220, 34 * len(cost)),
                      margin=dict(l=0, r=0, t=6, b=0))
    st.plotly_chart(fig, use_container_width=True)

    _alarm_cutoff_section(cfg, name)

    tuned = load_tuning(name)
    st.divider()
    st.subheader("Hyperparameter tuning")
    if tuned is None:
        st.info("No tuning run yet for this dataset. From a terminal:", icon="ℹ️")
        st.code(f"python -m src.tune --dataset {name} --all", language="bash")
        return

    st.caption(
        "Each model's grid — including the **alert threshold** — was searched on "
        "the validation slice, then the winner was evaluated once on test. The "
        "validation column chose the settings; the test columns are the honest "
        "result."
    )
    cols = ["name", "best_params", "quantile", "val_pr_auc", "test_pr_auc",
            "test_best_f1", "test_f1", "test_precision", "test_recall"]
    show = tuned[[c for c in cols if c in tuned.columns]]
    show = show.rename(columns={
        "name": "model", "best_params": "chosen settings",
        "quantile": "threshold quantile",
        "val_pr_auc": "val PR-AUC", "test_pr_auc": "test PR-AUC",
        "test_best_f1": "test best-F1", "test_f1": "test F1",
        "test_precision": "test precision", "test_recall": "test recall"})
    st.dataframe(show.sort_values("test PR-AUC", ascending=False),
                 use_container_width=True, hide_index=True)

    gap = tuned.assign(gap=tuned["val_pr_auc"] - tuned["test_pr_auc"])
    if (gap["gap"] > 0.3).all():
        st.warning(
            "**Every** model scores far lower on test than on validation. That is "
            "not overfitting — on this dataset the attack types are localised in "
            "time, so a chronological three-way split gives each slice a "
            "*different attack*. See the note below.", icon="⚠️")
        with st.expander("Why validation and test disagree on AIT"):
            st.markdown(
                """
The AIT attack campaign is a single timeline, so cutting it chronologically
splits it by **attack type**, not by sample:

| slice | attacks | what they are |
|---|---|---|
| train | 3,894 | DNS exfiltration only |
| validation | 11,299 | the web scan (7,695 lines) + DNS |
| test | 5,815 | DNS exfiltration, plus 19 lines of privilege escalation |

The web scan creates thousands of distinctive new URLs, so validation looks
easy. Test is almost entirely DNS exfiltration, which hides inside a log that
*already* has 28% never-seen-before templates — so novelty alone cannot
separate it. Measuring validation→test here is measuring generalisation
**across attack types**, which is a much harder question than it appears.
                """
            )
    else:
        worst = gap.sort_values("gap", ascending=False).iloc[0]
        if worst["gap"] > 0.1:
            st.warning(
                f"**{worst['name']}** scores {worst['gap']:.2f} PR-AUC lower on "
                f"test than on validation — a sign its settings fit the "
                f"validation slice rather than the problem.", icon="⚠️")


# ----------------------------------------------------------------------
@st.cache_data(show_spinner="Scoring the training data ...")
def _training_scores(dataset: str, model_name: str, demo: bool, _cfg: dict):
    """Suspicion scores of every NORMAL training line, for one model."""
    from src.benchmark import time_split
    from src.models import make
    from src.run_benchmark import prepare

    df, ctx, _ = prepare(dataset, _cfg, demo_mode=demo)
    split = time_split(df, 0.3)
    train_normal = split.train[split.train["label"] == 0]
    model = make(model_name)
    model.fit(train_normal, ctx)
    return np.asarray(model.train_scores(train_normal, ctx), dtype=float)


def _alarm_cutoff_section(cfg: dict, dataset: str) -> None:
    """Show how the alarm cut-off is chosen, and why it is not an average."""
    st.divider()
    st.subheader("Where the alarm line is drawn")
    st.markdown(
        "Every log line gets a **suspicion score**. The alarm goes off above a "
        "cut-off. That cut-off is *not* an average — an average sits in the "
        "middle of normal traffic, so half of all normal logs would alarm. "
        "Instead we pick a line near the top: **alarm on the most unusual X% "
        "of traffic**."
    )

    model_name = st.selectbox(
        "Model", ["lexical_stats", "novelty_knn", "template_frequency"],
        format_func=lambda m: {"lexical_stats": "Lexical statistics",
                               "novelty_knn": "Novelty (nearest neighbour)",
                               "template_frequency": "Template frequency"}[m],
        key="cutoff_model")
    try:
        scores = _training_scores(dataset, model_name, bool(cfg["demo_mode"]), cfg)
    except Exception as exc:
        st.info(f"Could not score this dataset: {exc}")
        return
    if len(scores) == 0:
        return

    target = st.select_slider(
        "Alarm on the most unusual …", [1, 5, 10, 20, 30, 50],
        value=20, format_func=lambda v: f"{v}% of traffic", key="cutoff_target")

    from src.benchmark import pick_threshold

    cut = pick_threshold(scores, 1 - target / 100)
    achieved = float((scores > cut).mean())

    c = st.columns(4)
    c[0].metric("Average score", f"{scores.mean():.2f}",
                help="Cutting here would alarm on about half of normal traffic")
    c[1].metric("Chosen cut-off", f"{cut:.2f}")
    c[2].metric("You asked for", f"top {target}%")
    c[3].metric("You actually get", f"top {achieved*100:.1f}%",
                delta=f"{(achieved*100 - target):+.1f} pts",
                delta_color="off")

    counts, edges = np.histogram(scores, bins=60)
    centres = (edges[:-1] + edges[1:]) / 2
    colours = ["#c0504d" if c_ > cut else "#9db9cc" for c_ in centres]
    fig = go.Figure(go.Bar(x=centres, y=counts, marker_color=colours,
                           hovertemplate="score %{x:.2f}<br>%{y:,} lines<extra></extra>"))
    fig.add_vline(x=cut, line=dict(color="#333", dash="dash", width=2))
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=24, b=0),
                      xaxis_title="suspicion score of a normal training line",
                      yaxis_title="lines", bargap=0.02,
                      title=dict(text="red = would alarm", x=0, font=dict(size=12)))
    st.plotly_chart(fig, use_container_width=True)

    if abs(achieved * 100 - target) > max(2.0, target * 0.25):
        ties = float((np.isclose(scores, cut)).mean())
        st.warning(
            f"**You asked for the top {target}% but got the top "
            f"{achieved*100:.1f}%.** Log files repeat the same message "
            f"constantly, so thousands of lines share an identical score — "
            f"{ties*100:.1f}% of lines sit exactly on this cut-off. There is no "
            f"line that splits them, so no cut-off achieves exactly {target}%. "
            f"This is why the cut-off has to be **tuned** rather than fixed.",
            icon="⚠️")
    else:
        st.caption(
            "The cut-off is chosen on the training data alone — no test label is "
            "ever consulted. Which percentage to use is decided on the "
            "validation slice, below.")
