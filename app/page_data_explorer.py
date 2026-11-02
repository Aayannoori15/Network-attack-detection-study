"""Page 2 - Data Explorer: what is actually in each dataset."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.loaders import dataset_info, load_dataset, summarize
from src.utils import human, project_path

DATASETS = {
    "AIT Log Data Set V2.0": "ait",
    "Loghub BGL": "bgl",
    "Loghub HDFS": "hdfs",
}

# A short, honest note about what each dataset can and cannot be used for.
NOTES = {
    "ait": (
        "Main dataset. Real multi-host testbed with per-line attack labels, so the "
        "**spread check is available**: hosts are grouped into types (mail server, web "
        "server, firewall, ...) and a real update would appear across a whole type."
    ),
    "bgl": (
        "Comparison dataset. Each line carries a node id, so the **spread check is "
        "available**. In the 2k sample most individual nodes appear only once, so "
        "config.yaml groups lines by *midplane* (the R<rack>-M<n> board) - all midplanes "
        "are identical hardware, which is exactly the homogeneous fleet the spread check needs."
    ),
    "hdfs": (
        "Comparison dataset for **detection accuracy only**. HDFS lines have no machine "
        "field, so the **spread check is switched off** for this dataset and detector C "
        "falls back to persistence and similarity. Sequences are grouped per block id, "
        "and labels come per block from anomaly_label.csv."
    ),
}


@st.cache_data(show_spinner="Loading and parsing logs ...")
def _load(name: str, demo: bool, cfg: dict) -> pd.DataFrame:
    """Cached load. Streamlit re-uses the result while the inputs are unchanged."""
    return load_dataset(name, cfg, demo_mode=demo)


def _missing_data_help(name: str, cfg: dict) -> None:
    """Tell the user exactly what to run if a dataset is not downloaded."""
    st.error(f"The **{name.upper()}** data is not in `data/raw/` yet.")
    if name == "ait":
        st.code(
            "# streams only the ~120 MB of text logs out of the 6.6 GB archive\n"
            "python scripts/extract_ait.py --remote",
            language="bash",
        )
    else:
        st.code("python scripts/download_loghub.py --samples", language="bash")


def render(cfg: dict) -> None:
    st.title("Data Explorer")

    label = st.radio("Dataset", list(DATASETS), horizontal=True)
    name = DATASETS[label]
    info = dataset_info(name, cfg)

    st.info(NOTES[name], icon="ℹ️")

    try:
        df = _load(name, bool(cfg["demo_mode"]), cfg)
    except FileNotFoundError:
        _missing_data_help(name, cfg)
        return
    if df.empty:
        _missing_data_help(name, cfg)
        return

    s = summarize(df)

    # ---------------- headline numbers ----------------
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Log lines", f"{s['lines']:,}")
    c2.metric("Hosts", f"{s['hosts']:,}", help="Machines, as defined for this dataset")
    c3.metric("Host types", f"{s['host_types']:,}")
    c4.metric("Log sources", f"{s['sources']:,}")
    c5.metric(
        "Attack lines",
        f"{s['attack_pct']:.2f}%",
        delta=f"{s['attack_lines']:,} lines",
        delta_color="off",
    )

    span = s["time_end"] - s["time_start"]
    st.caption(
        f"Time span: **{s['time_start']}** to **{s['time_end']}**  ({span})  |  "
        f"spread check: **{'available' if info['spread_supported'] else 'NOT available'}**  |  "
        f"demo mode: **{'on' if cfg['demo_mode'] else 'off'}**"
    )
    if s.get("unlabelled_lines"):
        st.warning(f"{s['unlabelled_lines']:,} lines have no label (shown as -1) and are "
                   f"excluded from the attack percentage.")
    if df.attrs.get("unparsed_timestamps"):
        st.warning(
            "When this dataset was parsed, some lines carried no readable timestamp "
            "and were dropped (counts per log source): "
            f"{df.attrs['unparsed_timestamps']}. For AIT these are Samba stderr messages "
            "written into Apache error logs; they have no time field at all, and none of "
            "them is labelled as attack-related."
        )

    st.divider()

    # ---------------- volume over time ----------------
    st.markdown("#### Log volume over time")
    freq = st.select_slider(
        "Bucket size", options=["1min", "5min", "10min", "30min", "1h", "6h", "1D"], value="1h"
    )
    vol = (
        df.set_index("timestamp")
        .groupby([pd.Grouper(freq=freq), "label"])
        .size()
        .reset_index(name="lines")
    )
    vol["kind"] = vol["label"].map({0: "normal", 1: "attack", -1: "unlabelled"})
    fig = px.bar(
        vol,
        x="timestamp",
        y="lines",
        color="kind",
        color_discrete_map={"normal": "#5b8db8", "attack": "#c0504d", "unlabelled": "#b0b0b0"},
        labels={"timestamp": "", "lines": "log lines"},
    )
    fig.update_layout(
        height=320, margin=dict(l=0, r=0, t=10, b=0), bargap=0,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ---------------- breakdowns ----------------
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Hosts per host type")
        per_type = (
            df.groupby("host_type")
            .agg(hosts=("host", "nunique"), lines=("label", "size"), attack_lines=("label", "sum"))
            .sort_values("lines", ascending=False)
        )
        per_type["attack_%"] = (per_type["attack_lines"] / per_type["lines"] * 100).round(2)
        st.dataframe(per_type, use_container_width=True)
        if info["spread_supported"]:
            usable = per_type[per_type["hosts"] >= cfg["trust"]["spread_min_hosts"]]
            st.caption(
                f"Host types with at least {cfg['trust']['spread_min_hosts']} hosts can be used "
                f"for the spread check: **{', '.join(usable.index) or 'none'}**."
            )

    with right:
        st.markdown("#### Lines per log source")
        per_src = (
            df.groupby("source")
            .agg(lines=("label", "size"), attack_lines=("label", "sum"))
            .sort_values("lines", ascending=False)
        )
        per_src["attack_%"] = (per_src["attack_lines"] / per_src["lines"] * 100).round(2)
        st.dataframe(per_src, use_container_width=True)

    st.divider()

    # ---------------- sample lines ----------------
    st.markdown("#### Sample log lines")
    f1, f2, f3 = st.columns([2, 2, 1])
    hosts = ["(all)"] + sorted(df["host"].unique().tolist())
    sources = ["(all)"] + sorted(df["source"].unique().tolist())
    host_pick = f1.selectbox("Host", hosts)
    src_pick = f2.selectbox("Log source", sources)
    only_attacks = f3.toggle("Attacks only", value=False)

    view = df
    if host_pick != "(all)":
        view = view[view["host"] == host_pick]
    if src_pick != "(all)":
        view = view[view["source"] == src_pick]
    if only_attacks:
        view = view[view["label"] == 1]

    st.caption(f"{len(view):,} matching lines")
    st.dataframe(
        view[["timestamp", "host", "host_type", "source", "label", "message"]].head(300),
        use_container_width=True,
        height=380,
    )

    # ---------------- where the data came from ----------------
    with st.expander("Where this data comes from on disk"):
        ds = info["config"]
        if name == "ait":
            path = project_path(cfg["paths"]["raw"], ds["testbed_dir"])
            st.write(f"Testbed folder: `{path}`")
            st.write(f"Log sources selected in config.yaml: `{list(ds['log_sources'])}`")
        else:
            path = project_path(cfg["paths"]["raw"], ds["log_file"])
            st.write(f"Log file: `{path}` ({human(path.stat().st_size)})")
        st.write(
            "Parsed output is cached as compressed Parquet in "
            f"`{cfg['paths']['processed']}/` and re-read from there on later runs."
        )
