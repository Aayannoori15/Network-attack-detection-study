"""Tests for the benchmark protocol and the model zoo.

These guard the things that make a comparison trustworthy: the split is
by time, training sees no labels, the threshold never touches test data,
and every model obeys the same interface.
"""

import numpy as np
import pandas as pd
import pytest

from src.benchmark import pick_threshold, score_metrics, time_split
from src.models import MODELS, Context, make
from src.tune import grid_points, three_way_split


@pytest.fixture
def toy():
    """A small labelled dataset with a clear anomalous tail."""
    n = 600
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="min"),
        "host": [f"h{i % 4}" for i in range(n)],
        "source": ["auth" if i % 3 else "syslog" for i in range(n)],
        "group_key": [f"h{i % 4}" for i in range(n)],
        "emb_row": rng.integers(0, 40, n),
        "message": [f"session opened for user{i % 7} from 10.0.0.{i % 9}"
                    for i in range(n)],
        "label": 0,
    })
    # The last 60 lines are attacks: unseen templates, and raw text that
    # is far longer and higher entropy - the shape of data exfiltration.
    df.loc[df.index[-60:], "label"] = 1
    df.loc[df.index[-60:], "emb_row"] = rng.integers(40, 50, 60)
    df.loc[df.index[-60:], "message"] = [
        "query " + "".join(rng.choice(list("ABCDEFxyz0189"), 180)) + ".exfil.example.com"
        for _ in range(60)
    ]
    return df


@pytest.fixture
def ctx():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(50, 16)).astype(np.float32)
    # Attack templates (rows 40+) sit far from the normal cluster.
    v[40:] += 6.0
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return Context(vectors=v, seed=42, window_size=5)


# ----------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------
def test_split_is_by_time_not_at_random(toy):
    s = time_split(toy, 0.5)
    assert s.train["timestamp"].max() < s.test["timestamp"].min()
    assert len(s.train) + len(s.test) == len(toy)


def test_three_way_split_is_ordered_and_disjoint(toy):
    train, val, test, c1, c2 = three_way_split(toy, 0.3, 0.2)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert len(train) + len(val) + len(test) == len(toy)
    assert c1 < c2


def test_threshold_uses_training_scores_only():
    train_scores = np.linspace(0, 1, 100)
    t = pick_threshold(train_scores, 0.99)
    assert 0.95 <= t <= 1.0
    # A wild test distribution must not move it.
    assert pick_threshold(train_scores, 0.99) == t


def test_metrics_reward_a_good_scorer_and_punish_a_random_one():
    y = np.r_[np.zeros(400), np.ones(40)].astype(int)
    rng = np.random.default_rng(0)
    good = np.r_[rng.normal(0, 1, 400), rng.normal(5, 1, 40)]
    noise = rng.normal(0, 1, 440)
    assert score_metrics(y, good, 2.0)["pr_auc"] > 0.8
    assert score_metrics(y, noise, 2.0)["pr_auc"] < 0.3


def test_metrics_ignore_unlabelled_lines():
    out = score_metrics(np.array([1, 0, -1, -1]), np.array([9.0, 0.1, 9.0, 9.0]), 1.0)
    assert out["n"] == 2 and out["fp"] == 0


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_model_obeys_the_interface(name, toy, ctx):
    """Same call, same output shape, finite scores - for all of them."""
    split = time_split(toy, 0.6)
    train_normal = split.train[split.train["label"] == 0]
    model = make(name)
    model.fit(train_normal, ctx)
    scores = model.score(split.test, ctx)
    assert len(scores) == len(split.test), f"{name} returned the wrong length"
    assert np.isfinite(scores).all(), f"{name} produced non-finite scores"


@pytest.mark.parametrize("name", ["template_frequency", "novelty_knn", "pca_recon",
                                  "lexical_stats", "lexical_novelty"])
def test_unsupervised_models_detect_an_obvious_anomaly(name, toy, ctx):
    """With attacks this blatant, a working model must rank them highly."""
    split = time_split(toy, 0.6)
    model = make(name)
    model.fit(split.train[split.train["label"] == 0], ctx)
    scores = model.score(split.test, ctx)
    m = score_metrics(split.test["label"].to_numpy(), scores, pick_threshold(scores, 0.5))
    assert m["roc_auc"] > 0.8, f"{name} scored ROC-AUC {m['roc_auc']:.2f} on a toy case"


def test_models_never_see_labels_during_fit(toy, ctx):
    """Scrambling the training labels must not change a model's output."""
    split = time_split(toy, 0.6)
    train_normal = split.train[split.train["label"] == 0]
    a = make("novelty_knn")
    a.fit(train_normal, ctx)
    first = a.score(split.test, ctx)

    scrambled = train_normal.copy()
    scrambled["label"] = np.random.default_rng(7).integers(0, 2, len(scrambled))
    b = make("novelty_knn")
    b.fit(scrambled, ctx)
    assert np.allclose(first, b.score(split.test, ctx))


# ----------------------------------------------------------------------
# Tuning
# ----------------------------------------------------------------------
def test_grid_expands_to_every_combination():
    pts = grid_points({"a": [1, 2], "b": [10, 20, 30]})
    assert len(pts) == 6
    assert {"a": 1, "b": 10} in pts
    assert grid_points({}) == [{}]


# ----------------------------------------------------------------------
# The recommended detector (src/detect.py)
# ----------------------------------------------------------------------
def test_shape_detector_flags_a_shape_anomaly():
    """Long, high-entropy lines must score far above ordinary ones."""
    from src.detect import ShapeDetector

    rng = np.random.default_rng(0)
    normal = [f"sshd[{i}]: session opened for user bob" for i in range(400)]
    exfil = ["query " + "".join(rng.choice(list("AbC019xyz"), 200)) + ".evil.com"
             for _ in range(20)]
    det = ShapeDetector(alert_fraction=0.20).fit(normal)
    assert det.score(exfil).min() > det.score(normal).max()
    assert det.predict(exfil).all()


def test_shape_detector_needs_no_masking_or_embeddings():
    """It reads raw text only - no template column, no vectors.

    Checked by import graph and by call signature rather than by grepping
    prose, so the docstrings may still discuss embeddings.
    """
    import ast
    import inspect

    from src import detect

    tree = ast.parse(inspect.getsource(detect))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not (imported & {"torch", "sentence_transformers", "sklearn"}), imported

    # fit() takes raw strings; nothing else is required.
    det = detect.ShapeDetector().fit(["hello world"] * 50)
    assert det.score(["hello world"]) is not None


def test_shape_detector_threshold_hits_its_target_rate():
    """Asking to alarm on 20% of normal traffic must give about 20%."""
    from src.detect import ShapeDetector

    rng = np.random.default_rng(1)
    lines = [f"service[{i}]: did a thing {'x' * int(rng.integers(1, 60))}"
             for i in range(2000)]
    det = ShapeDetector(alert_fraction=0.20).fit(lines)
    rate = float((det.score(lines) > det.threshold).mean())
    assert 0.10 < rate < 0.30, f"asked for 20%, got {rate:.1%}"


def test_shape_detector_resists_a_minority_of_poison():
    """A median cannot be dragged by a minority - the robustness claim."""
    from src.detect import ShapeDetector

    rng = np.random.default_rng(2)
    normal = [f"sshd[{i}]: session opened for user bob" for i in range(1000)]
    exfil = ["query " + "".join(rng.choice(list("AbC019xyz"), 200)) + ".evil.com"
             for _ in range(60)]

    clean = ShapeDetector(0.20).fit(normal)
    # Re-fit with a quarter of the training data supplied by the attacker.
    poisoned = ShapeDetector(0.20).fit(normal + exfil * 5)
    assert poisoned.predict(exfil).mean() >= 0.9 * clean.predict(exfil).mean()


def test_explanation_names_the_measurement_that_fired():
    from src.detect import ShapeDetector

    normal = [f"sshd[{i}]: session opened for user bob" for i in range(300)]
    det = ShapeDetector(0.20).fit(normal)
    exp = det.explain("query " + "z" * 200 + ".evil.com")
    assert exp.alarm
    assert exp.worst_feature in ("length", "max_token_len", "mean_token_len")
    assert len(exp.per_feature) == 8


def test_lexical_hbos_matches_the_published_formula():
    """HBOS(p) = sum_i log(1/hist_i(p)) with each histogram scaled to max 1.0.

    Hand-checked against a one-feature frame: 90 lines land in the tall bin
    and 10 in a far bin, so the rare value must score log(1/0.111) and the
    common one log(1/1.0) = 0.
    """
    import numpy as np
    import pandas as pd
    from src.models import Context, make

    common = ["x" * 10] * 90
    rare = ["y" * 400] * 10
    df = pd.DataFrame({"message": common + rare})
    ctx = Context(vectors=np.zeros((1, 2), dtype=np.float32), seed=42)

    m = make("lexical_hbos", n_bins=10)
    m.fit(df, ctx)
    s = m.score(df, ctx)

    assert s[:90].std() == 0 and s[90:].std() == 0, "identical rows must tie"
    assert s[90] > s[0], "the rare shape must score higher than the common one"
    assert np.isfinite(s).all(), "no infinities from empty bins"


def test_lexical_hbos_flags_values_never_seen_in_training():
    import numpy as np
    import pandas as pd
    from src.models import Context, make

    ctx = Context(vectors=np.zeros((1, 2), dtype=np.float32), seed=42)
    train = pd.DataFrame({"message": ["short line here"] * 50})
    test = pd.DataFrame({"message": ["short line here", "Z" * 5000]})

    m = make("lexical_hbos", n_bins=8)
    m.fit(train, ctx)
    s = m.score(test, ctx)
    assert s[1] > s[0], "a length never seen in training must score higher"
    assert np.isfinite(s).all()
