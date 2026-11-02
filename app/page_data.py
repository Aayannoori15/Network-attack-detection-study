"""Page 1 - Data: what the logs actually look like."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.common import DATASETS
from src.loaders import load_dataset, summarize
from src.preprocess import add_masked_column, template_stats

NOTES = {
    "ait": "Real multi-host testbed with per-line attack labels. 10 machines in 6 "
           "roles (mail, web, firewall, DNS, VPN, file share) and 8 log types.",
    "bgl": "Supercomputer logs. Each line carries a node id; lines are grouped by "
           "midplane board, giving a fleet of identical machines.",
    "hdfs": "Hadoop logs. No machine field; labels are per block id. The 2k sample "
            "is a random sample of blocks, so most blocks have only one line.",
}


@st.cache_data(show_spinner="Loading logs ...")
def _load(name: str, demo: bool, _cfg: dict) -> pd.DataFrame:
    return load_dataset(name, _cfg, demo_mode=demo)


@st.cache_data(show_spinner="Building templates ...")
def _masked(name: str, demo: bool, _cfg: dict) -> pd.DataFrame:
    return add_masked_column(load_dataset(name, _cfg, demo_mode=demo))


def render(cfg: dict) -> None:
    st.title("Data")
    label = st.radio("Dataset", list(DATASETS), horizontal=True)
    name = DATASETS[label]
    st.caption(NOTES[name])

    try:
        df = _load(name, bool(cfg["demo_mode"]), cfg)
    except FileNotFoundError:
        st.error(f"{name.upper()} is not downloaded yet.")
        st.code("python scripts/download_loghub.py --samples" if name != "ait"
                else "python scripts/extract_ait.py --remote", language="bash")
        return
    if df.empty:
        st.error(f"{name.upper()} loaded no rows.")
        return

    s = summarize(df)
    c = st.columns(5)
    c[0].metric("Log lines", f"{s['lines']:,}")
    c[1].metric("Machines", f"{s['hosts']:,}")
    c[2].metric("Machine roles", f"{s['host_types']:,}")
    c[3].metric("Log types", f"{s['sources']:,}")
    c[4].metric("Attack lines", f"{s['attack_pct']:.1f}%", f"{s['attack_lines']:,}",
                delta_color="off")
    st.caption(f"{s['time_start']} → {s['time_end']}")

    st.divider()
    st.subheader("Where the attacks are")
    by_source = (df.groupby("source")
                 .agg(lines=("label", "size"), attacks=("label", "sum"))
                 .sort_values("attacks", ascending=False).reset_index())
    by_source["attack %"] = (by_source["attacks"] / by_source["lines"] * 100).round(2)

    left, right = st.columns([3, 2], gap="large")
    with left:
        fig = px.bar(by_source, x="source", y=["lines", "attacks"], barmode="overlay",
                     log_y=True, color_discrete_sequence=["#9db9cc", "#c0504d"],
                     labels={"value": "lines (log scale)", "source": ""})
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                          legend=dict(orientation="h", y=1.05, x=0, title=None))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.dataframe(by_source, use_container_width=True, hide_index=True, height=300)

    st.divider()
    st.subheader("Volume over time")
    freq = st.select_slider("Bucket", ["10min", "30min", "1h", "6h", "1D"], value="1h")
    vol = (df.set_index("timestamp").groupby([pd.Grouper(freq=freq), "label"])
           .size().reset_index(name="lines"))
    vol["kind"] = vol["label"].map({0: "normal", 1: "attack", -1: "unlabelled"})
    fig = px.bar(vol, x="timestamp", y="lines", color="kind",
                 color_discrete_map={"normal": "#5b8db8", "attack": "#c0504d",
                                     "unlabelled": "#b0b0b0"},
                 labels={"timestamp": "", "lines": "lines"})
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), bargap=0,
                      legend=dict(orientation="h", y=1.05, x=0, title=None))
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Raw lines")
    f1, f2 = st.columns([3, 1])
    src = f1.selectbox("Log type", ["(all)"] + sorted(df["source"].unique()))
    only_att = f2.toggle("Attacks only")
    view = df if src == "(all)" else df[df["source"] == src]
    if only_att:
        view = view[view["label"] == 1]
    st.caption(f"{len(view):,} lines")
    st.dataframe(view[["timestamp", "host", "source", "label", "message"]].head(200),
                 use_container_width=True, hide_index=True, height=300)

    with st.expander("How a raw line becomes a template"):
        st.write("Variable parts are masked so that the same kind of event collapses "
                 "to one template. Only unique templates get embedded, which is what "
                 "keeps the pipeline fast.")
        md = _masked(name, bool(cfg["demo_mode"]), cfg)
        stats = template_stats(md)
        a, b, c2 = st.columns(3)
        a.metric("Distinct raw messages", f"{stats['unique_raw_messages']:,}")
        b.metric("Distinct templates", f"{stats['unique_templates']:,}")
        c2.metric("Compression", f"{stats['compression']:.1f}×")
        sample = md[md["source"] == (src if src != "(all)" else md["source"].iloc[0])]
        st.dataframe(sample[["message", "masked"]].head(12),
                     use_container_width=True, hide_index=True)
