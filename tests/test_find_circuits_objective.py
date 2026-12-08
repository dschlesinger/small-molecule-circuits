"""The regression/classification split in ``find_circuits.py``.

The thing worth guarding here is ``size_target``. ``--threshold 0.70`` has two
different correct meanings depending on the objective, and the wrong one is not
an error -- it silently reports a circuit that barely beats a coin flip as
"70% of the full probe". Everything else in this file is scaffolding for that.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def _load():
    path = os.path.join(_ROOT, "scripts", "find_circuits.py")
    spec = importlib.util.spec_from_file_location("find_circuits_under_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fc = pytest.importorskip_module = None

torch = pytest.importorskip("torch")
sklearn = pytest.importorskip("sklearn")
fc = _load()


# ----------------------------------------------------------------------------------
# dataset presets
# ----------------------------------------------------------------------------------
def test_dataset_presets_fill_defaults():
    for name, expect_obj in [
        ("pxr", "regression"),
        ("tox21", "classification"),
        ("tox21-complete", "classification"),
    ]:
        args = fc.parse_args(["--dataset", name])
        assert args.objective == expect_obj
        assert args.csv and args.smiles_column and args.target_column


def test_explicit_flags_beat_the_preset():
    args = fc.parse_args(
        ["--dataset", "tox21", "--target-column", "NR-AR", "--objective", "regression"]
    )
    assert args.target_column == "NR-AR"
    assert args.objective == "regression"
    # the preset still supplies what was not overridden
    assert args.smiles_column == "smiles"


def test_tox21_complete_points_at_the_complete_case_file():
    args = fc.parse_args(["--dataset", "tox21-complete"])
    assert args.csv.endswith("tox21_complete.csv")


# ----------------------------------------------------------------------------------
# the threshold, which is the part that silently goes wrong
# ----------------------------------------------------------------------------------
def test_regression_target_is_a_fraction_of_the_score():
    assert fc.size_target(0.68, 0.70, "regression") == pytest.approx(0.476)
    assert fc.chance_level("regression") == 0.0


def test_classification_target_is_a_fraction_of_the_lift_over_chance():
    # The naive reading, 0.70 * 0.80 = 0.56, is barely above chance. The right
    # answer keeps 70% of what the probe actually learned over coin-flipping.
    assert fc.size_target(0.80, 0.70, "classification") == pytest.approx(0.71)
    assert fc.chance_level("classification") == 0.5


def test_a_chance_level_probe_cannot_be_beaten_by_the_threshold():
    """At chance, the target equals chance -- so nothing 'clears' it by luck."""
    assert fc.size_target(0.5, 0.70, "classification") == pytest.approx(0.5)
    assert fc.size_target(0.0, 0.70, "regression") == pytest.approx(0.0)


def test_full_threshold_recovers_the_full_score():
    for obj, full in (("regression", 0.68), ("classification", 0.80)):
        assert fc.size_target(full, 1.0, obj) == pytest.approx(full)


def test_min_usable_floor_sits_above_chance_for_both_objectives():
    for obj in ("regression", "classification"):
        assert fc.min_usable(obj) > fc.chance_level(obj)


def test_metric_name_tracks_the_objective():
    assert fc.metric_name("classification") == "ROC AUC"
    assert fc.metric_name("regression") == "Spearman"


# ----------------------------------------------------------------------------------
# the probe
# ----------------------------------------------------------------------------------
def _separable(n=240, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    logit = 2.0 * X[:, 0] - 1.0 * X[:, 1]
    y = (logit + 0.3 * rng.normal(size=n) > 0).astype(float)
    return X, y


def test_classification_probe_reports_auc_as_primary():
    X, y = _separable()
    s = fc.fit_probe(X[:160], y[:160], X[160:], y[160:], objective="classification")
    assert s["primary"] == pytest.approx(s["roc_auc"])
    assert s["primary"] > 0.8
    assert 0.0 <= s["base_rate"] <= 1.0
    assert s["n_positive"] == int(y[160:].sum())


def test_regression_probe_reports_spearman_as_primary():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 5))
    y = X[:, 0] * 3.0 + rng.normal(size=200) * 0.2
    s = fc.fit_probe(X[:140], y[:140], X[140:], y[140:], objective="regression")
    assert s["primary"] == pytest.approx(s["spearman"])
    assert s["primary"] > 0.8


def test_fit_ridge_alias_still_works():
    """Existing callers and saved tooling keep working unchanged."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 4))
    y = X[:, 0] + rng.normal(size=120) * 0.1
    a = fc.fit_ridge(X[:80], y[:80], X[80:], y[80:])
    b = fc.fit_probe(X[:80], y[:80], X[80:], y[80:], objective="regression")
    assert a["spearman"] == pytest.approx(b["spearman"])


def test_every_score_dict_carries_the_keys_the_report_reads():
    X, y = _separable()
    needed = {"primary", "spearman", "pearson", "r2", "rmse", "alpha", "n_features"}
    clf = fc.fit_probe(X[:160], y[:160], X[160:], y[160:], objective="classification")
    reg = fc.fit_probe(X[:160], X[:160, 0], X[160:], X[160:, 0], objective="regression")
    assert needed <= set(clf)
    assert needed <= set(reg)


def test_imbalanced_classes_do_not_collapse_to_the_majority():
    """A 3% positive rate is Tox21's worst assay. Unweighted, the probe would
    predict 'inactive' for everything and still look fine on accuracy."""
    rng = np.random.default_rng(3)
    n, d = 600, 5
    X = rng.normal(size=(n, d))
    score = 2.5 * X[:, 0]
    thresh = np.quantile(score, 0.97)
    y = (score > thresh).astype(float)
    s = fc.fit_probe(X[:400], y[:400], X[400:], y[400:], objective="classification")
    assert s["base_rate"] < 0.10
    assert s["primary"] > 0.8, "balanced weighting should still rank the rare class"


def test_classification_probe_is_linear_so_attribution_can_wrap_it():
    """The circuit machinery needs a readout linear in the pooled latents."""
    from molcircuits.eval.attribution import LinearLatentReadout

    X, y = _separable()
    _, model, scaler = fc.fit_probe(
        X[:160], y[:160], X[160:], y[160:], objective="classification", return_parts=True
    )
    readout = LinearLatentReadout.from_sklearn(model, scaler=scaler, n_features=X.shape[1])
    got = readout(torch.as_tensor(X[160:], dtype=torch.float32)).numpy()
    want = model.decision_function(scaler.transform(X[160:]))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
