"""Page 1 - Overview: the idea in one paragraph plus the pipeline diagram."""

from __future__ import annotations

import streamlit as st

# The pipeline, drawn client-side by Streamlit's graphviz support, so there
# is nothing extra to install.
PIPELINE_DOT = """
digraph pipeline {
  rankdir=LR;
  graph [bgcolor="transparent", pad=0.2, nodesep=0.35, ranksep=0.55];
  node  [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11,
         color="#44546a", fillcolor="#eef2f7", penwidth=1.2, height=0.55];
  edge  [color="#7f8c99", penwidth=1.1, arrowsize=0.7];

  logs      [label="Logs\\n(AIT / BGL / HDFS)"];
  embed     [label="Embeddings\\nall-MiniLM-L6-v2"];
  detector  [label="Detector\\nnext-log prediction", fillcolor="#e3eefb"];
  drift     [label="Drift monitor\\nMMD per window", fillcolor="#e3eefb"];
  trust     [label="Trust score\\npersistence + similarity + spread",
             fillcolor="#fff4e0", color="#b2762e"];

  adapt   [label="ADAPT\\ntrust > 0.7", shape=box, fillcolor="#e4f5e9", color="#3f8f5c"];
  ask     [label="ASK ANALYST\\n0.3 - 0.7",  shape=box, fillcolor="#fff8e1", color="#b2762e"];
  alert   [label="ALERT\\ntrust < 0.3",  shape=box, fillcolor="#fdeaea", color="#b64c4c"];

  logs -> embed;
  embed -> detector;
  embed -> drift;
  detector -> trust;
  drift -> trust;
  trust -> adapt;
  trust -> ask;
  trust -> alert;
  adapt -> detector [label=" update adapter ", style=dashed, fontsize=9, fontcolor="#7f8c99"];
}
"""


def render(cfg: dict) -> None:
    st.title("Hiding Behind Updates")
    st.subheader("Poisoning drift-adaptive log anomaly detectors, and a spread-aware defense")

    st.markdown(
        """
Log anomaly detectors have to **adapt** over time, because software updates change how
programs write their logs. A detector that never adapts drowns the analyst in false alarms
after every update. But adaptation is itself an attack surface: an attacker who makes
malicious activity *look like an update* can get the detector to **learn the attack as
normal**. The attacker only has to be persistent and to stay close to the wording of
existing logs - exactly the two signals a naive adaptive detector uses to decide that a
change is a legitimate update.

Our defense asks a different question **before** adapting: *does this change behave like a
real software update?* A real update is rolled out to a whole class of machines, so it shows
up on **most hosts of the same type**. An attacker who has compromised one or two machines
cannot produce that pattern. We combine three checks into a single **trust score** -
persistence over time, similarity to known-normal logs, and **spread across hosts of the
same type** - and only adapt when all three agree.
        """
    )

    st.divider()
    st.markdown("#### Pipeline")
    st.graphviz_chart(PIPELINE_DOT, use_container_width=True)

    st.divider()
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("#### The three checks")
        st.markdown(
            """
| Check | Question it answers | Fooled on its own by |
|---|---|---|
| **Persistence** | Does the change last over many windows? | An attacker who simply repeats the attack |
| **Similarity** | Do the new logs read like known-normal logs? | An attacker who copies normal wording |
| **Spread** | Do *most hosts of this type* show it? | **Nothing** - a 1-2 host foothold cannot fake a fleet-wide rollout |
            """
        )
        t = cfg["trust"]
        st.caption(
            f"Decision thresholds from config.yaml: adapt if trust > {t['adapt_threshold']}, "
            f"alert if trust < {t['alert_threshold']}, otherwise ask an analyst. "
            f"Weights: {t['weights']}."
        )

    with right:
        st.markdown("#### The three detectors compared")
        st.markdown(
            """
| | Detector | Adapts when |
|---|---|---|
| **A** | Static | never - the baseline that cannot follow an update |
| **B** | Naive adaptive | drift persists **and** new logs look similar (the vulnerable baseline) |
| **C** | Spread-aware (ours) | all three checks pass, with a rate limit on adaptation |
            """
        )
        st.caption(
            "Every number shown anywhere in this app is computed from the data at run time. "
            "Nothing is hard-coded."
        )

    st.divider()
    st.markdown("#### Build status")
    st.markdown(
        """
All nine build steps are complete: loaders for AIT / BGL / HDFS, masking and cached
embeddings, the next-log detector with adapter and replay buffer, the MMD drift monitor,
the update and disguised-attack simulators, the trust score, and the full A / B / C
comparison with export.

**Start at page 3 (Scenario Builder)**, press *Run scenario*, then walk through
pages 4 to 7.
        """
    )
