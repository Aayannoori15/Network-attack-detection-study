"""Build every figure in the paper from results/ . Vector PDF, print-safe.

Palette: dataviz reference categorical slots 1,2,3,7,8 - validated
(worst adjacent CVD dE 9.2, normal-vision 27.6). Aqua sits under 3:1 on
white, so every series also carries a direct label and a distinct marker;
that doubles as grayscale relief for print.
"""
import json
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.use("Agg")
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#52514e", "axes.linewidth": 0.7,
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "text.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b",
    "grid.color": "#e3e2dd", "grid.linewidth": 0.6,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
BLUE, ORANGE, AQUA, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e34948"
GREY, INK2 = "#8a8a84", "#52514e"
FIGS = "paper/figs"

NICE = {
    "lexical_stats": "Lexical statistics", "lexical_novelty": "Lexical + novelty",
    "lexical_iforest": "Lexical + iForest", "lexical_hbos": "Lexical + HBOS", "template_frequency": "Template frequency",
    "per_source_frequency": "Per-source frequency", "novelty_knn": "Novelty (k-NN)",
    "isolation_forest": "Isolation Forest", "lof": "Local Outlier Factor",
    "ocsvm": "One-class SVM", "pca_recon": "PCA reconstruction",
    "sequence_lstm": "LSTM next-log", "hybrid": "Hybrid (novelty+LSTM)",
}
FAMILY = {
    "lexical_stats": "lexical", "lexical_novelty": "lexical", "lexical_iforest": "lexical",
    "lexical_hbos": "lexical",
    "template_frequency": "counting", "per_source_frequency": "counting", "novelty_knn": "counting",
    "isolation_forest": "classical ML", "lof": "classical ML", "ocsvm": "classical ML",
    "pca_recon": "classical ML", "sequence_lstm": "sequence", "hybrid": "sequence",
}
FAM_COLOR = {"lexical": ORANGE, "counting": BLUE, "classical ML": VIOLET, "sequence": AQUA}


# ----------------------------------------------------------------- Fig 2
def fig_comparison():
    d = pd.read_csv("results/tuning/ait_summary.csv").sort_values("test_roc_auc")
    d["lbl"] = d.model.map(NICE)
    d["col"] = d.model.map(FAMILY).map(FAM_COLOR)
    y = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.15), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, metric, title in ((axes[0], "test_roc_auc", "ROC-AUC"),
                              (axes[1], "test_pr_auc", "PR-AUC")):
        v = d[metric].to_numpy()
        ax.barh(y, v, color=d.col, height=0.62, zorder=3)
        for i, val in enumerate(v):
            ax.text(val + 0.012, i, f"{val:.3f}", va="center", fontsize=7.2, color=INK2)
        ax.set_xlim(0, max(v) * 1.26)
        ax.set_title(title, pad=6)
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)
    axes[0].axvline(0.5, color=GREY, ls=(0, (3, 2)), lw=0.8, zorder=4)
    axes[0].text(0.5, 0.75, " chance", fontsize=7, color=GREY, va="center")
    axes[0].set_yticks(y, d.lbl)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=6, color=c, label=f)
               for f, c in FAM_COLOR.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.07))
    fig.savefig(f"{FIGS}/fig_comparison.pdf")
    plt.close(fig)


# ----------------------------------------------------------------- Fig 3
def fig_poisoning():
    r = pd.read_csv("results/robustness/ait.csv")
    order = ["lexical_stats", "template_frequency", "lexical_novelty",
             "novelty_knn", "sequence_lstm"]
    colors = {"lexical_stats": ORANGE, "template_frequency": BLUE,
              "lexical_novelty": AQUA, "novelty_knn": VIOLET, "sequence_lstm": RED}
    marks = {"lexical_stats": "o", "template_frequency": "s", "lexical_novelty": "^",
             "novelty_knn": "D", "sequence_lstm": "v"}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.65), gridspec_kw={"wspace": 0.26})
    for ax, metric, lab in ((axes[0], "roc_auc", "ROC-AUC"), (axes[1], "f1", "F1")):
        g = r.groupby(["model", "poison_target"])[metric]
        mean, sd = g.mean().unstack(), g.std().unstack()
        x = mean.columns.to_numpy() * 100
        for m in order:
            ax.errorbar(x, mean.loc[m], yerr=sd.loc[m], color=colors[m],
                        marker=marks[m], ms=4, lw=1.6, capsize=2, elinewidth=0.8, zorder=3)
        ax.set_xlabel("attacker's share of training data (%)")
        ax.set_ylabel(lab)
        ax.grid(axis="y", zorder=0); ax.set_axisbelow(True)
        ax.set_xticks([0, 25, 50, 75, 90])
        if metric == "roc_auc":
            ax.axhline(0.5, color=GREY, ls=(0, (3, 2)), lw=0.8, zorder=2)
            ax.text(2, 0.515, "chance", fontsize=7, color=GREY)
            ax.set_ylim(0.05, 1.03)
            ax.text(90, mean.loc["lexical_stats"].iloc[-1] + 0.035,
                    NICE["lexical_stats"], fontsize=7, color=ORANGE, ha="right")
            ax.text(90, mean.loc["template_frequency"].iloc[-1] - 0.085,
                    NICE["template_frequency"], fontsize=7, color=BLUE, ha="right")
            ax.text(34, 0.655, NICE["lexical_novelty"], fontsize=7, color=AQUA,
                    ha="center")
        else:
            ax.set_ylim(-0.02, 0.72)
    handles = [plt.Line2D([], [], color=colors[m], marker=marks[m], ms=4, lw=1.6,
                          label=NICE[m]) for m in order]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.19))
    fig.savefig(f"{FIGS}/fig_poisoning.pdf")
    plt.close(fig)


# ----------------------------------------------------------------- Fig 4
def fig_ablation():
    d = pd.read_csv("results/ablation/ait.csv").sort_values("gain")
    d["lbl"] = d.model.map(NICE)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    cols = [GREY if abs(g) < 1e-9 else (BLUE if g > 0 else RED) for g in d.gain]
    ax.barh(y, d.gain, color=cols, height=0.6, zorder=3)
    for i, g in enumerate(d.gain):
        off = -0.006 if g < 0 else 0.006
        ha = "right" if g < 0 else "left"
        ax.text(g + off, i, f"{g:+.3f}" if abs(g) > 1e-9 else "0.000",
                va="center", ha=ha, fontsize=7.2, color=INK2)
    ax.axvline(0, color=INK2, lw=0.9, zorder=4)
    ax.set_yticks(y, d.lbl)
    ax.set_xlabel("F1 change when real embeddings replace random unit vectors")
    ax.set_xlim(-0.205, 0.075)
    ax.grid(axis="x", zorder=0); ax.set_axisbelow(True)
    ax.text(-0.2, len(d) - 0.35, "real embeddings HURT", fontsize=7.5, color=RED, va="top")
    ax.text(0.031, 5.5, "no change:\nnever reads them", fontsize=7.5, color=GREY,
            va="center")
    fig.savefig(f"{FIGS}/fig_ablation.pdf")
    plt.close(fig)


# ----------------------------------------------------------------- Fig 5
def fig_threshold():
    d = pd.read_csv("results/paper/threshold_sweep_lexical_stats.csv")
    q = d["quantile"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    for col, c, m in (("recall", BLUE, "o"), ("precision", ORANGE, "s"), ("f1", VIOLET, "^")):
        ax.plot(q * 100, d[col], color=c, lw=1.7, zorder=3)
        ax.plot(q[::10] * 100, d[col].to_numpy()[::10], ls="", marker=m, ms=3.6,
                color=c, zorder=4)
    bi = int(d.f1.idxmax()); bq, bf = float(q[bi]), float(d.f1.iloc[bi])
    cliff = float(q[(q > bq) & (d.f1.to_numpy() < 0.01)].min())
    ax.axvspan(cliff * 100, 99.5, color="#fdecea", zorder=0)
    ax.text((cliff * 100 + 99.5) / 2, 0.30, "collapse", fontsize=7.4, color=RED,
            ha="center", va="center", rotation=90)
    ax.axvline(bq * 100, color=INK2, ls=(0, (3, 2)), lw=0.9, zorder=5)
    ax.annotate(f"best F1 {bf:.3f}\nq={bq:.3f}", xy=(bq * 100, bf), xytext=(70, 0.80),
                fontsize=7.4, color=INK2,
                arrowprops=dict(arrowstyle="->", lw=0.7, color=INK2))
    ax.text(51, 0.985, "Recall", color=BLUE, fontsize=7.6, va="top")
    ax.text(51, 0.135, "Precision", color=ORANGE, fontsize=7.6)
    ax.text(51, 0.232, "F1", color=VIOLET, fontsize=7.6)
    ax.set_xlabel("threshold quantile of training scores (%)")
    ax.set_ylabel("score on AIT test split")
    ax.set_xlim(50, 99.5); ax.set_ylim(-0.03, 1.05)
    ax.grid(axis="y", zorder=1); ax.set_axisbelow(True)
    fig.savefig(f"{FIGS}/fig_threshold.pdf")
    plt.close(fig)


# ----------------------------------------------------------------- Fig 1
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(6.6, 2.15))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

    def box(x, y, w, text, fc, ec, fs=7.4, h=11):
        ax.add_patch(mpl.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.6",
            fc=fc, ec=ec, lw=0.9, zorder=3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, zorder=4, linespacing=1.35)

    def arrow(x0, x1, y):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color=INK2), zorder=2)

    ax.text(0, 39.5, "Conventional pipeline", fontsize=8.2, color=INK2, style="italic")
    xs = [0, 21, 42, 63, 84]
    labs = ["raw log\nline", "parse to\ntemplate", "384-d\nembedding", "model\n(LSTM / IF / …)",
            "anomaly\nscore"]
    for i, (x, t) in enumerate(zip(xs, labs)):
        shade = "#f3f2ee" if i in (1, 2, 3) else "#ffffff"
        box(x, 25, 16, t, shade, "#b9b8b1")
        if i < 4:
            arrow(x + 16.8, x + 20.2, 30.5)
    ax.add_patch(mpl.patches.FancyBboxPatch(
        (19.6, 22.6), 61.8, 16, boxstyle="round,pad=0.5,rounding_size=1.5",
        fc="none", ec=RED, lw=0.9, ls=(0, (3, 2)), zorder=5))
    ax.text(50.5, 20.0, "removed — parsing, embeddings and training all skipped",
            fontsize=7.2, color=RED, ha="center", va="top")

    ax.text(0, 12.5, "This work", fontsize=8.2, color=INK2, style="italic")
    box(0, 0, 16, "raw log\nline", "#ffffff", "#b9b8b1")
    arrow(16.8, 20.2, 5.5)
    box(21, 0, 37, "8 shape measurements\n|x − median| / IQR  (train profile)",
        "#fdf0e8", ORANGE)
    arrow(58.8, 62.2, 5.5)
    box(63, 0, 16, "max over\nthe 8", "#fdf0e8", ORANGE)
    arrow(79.8, 83.2, 5.5)
    box(84, 0, 16, "anomaly\nscore", "#ffffff", "#b9b8b1")
    fig.savefig(f"{FIGS}/fig_pipeline.pdf")
    plt.close(fig)


for f in (fig_pipeline, fig_comparison, fig_poisoning, fig_ablation, fig_threshold):
    f(); print("ok:", f.__name__)
