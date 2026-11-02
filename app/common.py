"""Small helpers shared by the pages."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.utils import project_path

# Plain, readable names for the models.
MODEL_LABELS = {
    "lexical_stats": "Lexical statistics",
    "lexical_iforest": "Lexical + Isolation Forest",
    "lexical_novelty": "Lexical + novelty",
    "template_frequency": "Template frequency",
    "per_source_frequency": "Per-source frequency",
    "novelty_knn": "Novelty (nearest neighbour)",
    "isolation_forest": "Isolation Forest",
    "lof": "Local Outlier Factor",
    "ocsvm": "One-class SVM",
    "pca_recon": "PCA reconstruction",
    "sequence_lstm": "LSTM next-log",
    "hybrid": "Hybrid (novelty + LSTM)",
}
MODEL_FAMILY = {
    "lexical_stats": "lexical",
    "lexical_iforest": "lexical",
    "lexical_novelty": "lexical",
    "template_frequency": "counting",
    "per_source_frequency": "counting",
    "novelty_knn": "counting",
    "isolation_forest": "classical ML",
    "lof": "classical ML",
    "ocsvm": "classical ML",
    "pca_recon": "classical ML",
    "sequence_lstm": "sequence",
    "hybrid": "sequence",
}
DATASETS = {"AIT (multi-host testbed)": "ait", "BGL (supercomputer)": "bgl",
            "HDFS (hadoop)": "hdfs"}


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def benchmark_dir() -> Path:
    return project_path("results", "benchmark")


def load_benchmark(dataset: str) -> pd.DataFrame | None:
    path = benchmark_dir() / f"{dataset}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["name"] = df["model"].map(label)
    df["family"] = df["model"].map(MODEL_FAMILY)
    return df


def load_per_source(dataset: str) -> pd.DataFrame | None:
    path = benchmark_dir() / f"{dataset}_per_source.csv"
    return pd.read_csv(path) if path.exists() else None


def load_tuning(dataset: str) -> pd.DataFrame | None:
    path = project_path("results", "tuning") / f"{dataset}_summary.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["name"] = df["model"].map(label)
    return df


def no_results_yet(dataset: str) -> None:
    st.info(
        f"No benchmark has been run for **{dataset.upper()}** yet. "
        "Run it from a terminal:", icon="ℹ️")
    st.code(f"python -m src.run_benchmark --dataset {dataset}", language="bash")
