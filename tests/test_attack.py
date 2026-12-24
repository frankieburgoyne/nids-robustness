import numpy as np
import pandas as pd
from conftest import make_fake_flows
from nids import columns as C
from nids.features import clean, add_labels, feature_matrix
from nids.train import make_model, score
from nids.attack import controllable_features, feature_budgets, evade

def _setup(budget=0.5):
    X, _, _ = feature_matrix(add_labels(clean(make_fake_flows(600))))
    y = (X[C.FWD_PKT_LEN_MEAN_COL] < 300).astype(int)  # "attacks" have small packets
    m = make_model("xgb").fit(X, y)
    cols = controllable_features(list(X.columns))
    budgets = feature_budgets(X[y == 0], cols, budget)
    X_att = X[(y == 1) & (score(m, X) > 0.5)].head(50)
    return m, X_att, budgets

def test_evade_only_increases_and_respects_budget():
    m, X_att, b = _setup()
    X_adv, _ = evade(m, X_att, 0.5, b)
    diff = X_adv[b.index] - X_att[b.index]
    assert (diff >= -1e-6).all().all() and (diff <= b + 1e-6).all().all()

def test_evade_leaves_uncontrolled_alone():
    m, X_att, b = _setup()
    X_adv, _ = evade(m, X_att, 0.5, b)
    others = [c for c in X_att.columns if c not in b.index and c not in C.DERIVED_COLS]
    pd.testing.assert_frame_equal(X_adv[others], X_att[others])

def test_derived_features_recomputed():
    m, X_att, b = _setup()
    X_adv, _ = evade(m, X_att, 0.5, b)
    expected = X_adv[C.FWD_BYTES_COL] / X_adv[C.FWD_PKTS_COL]
    assert np.allclose(X_adv[C.FWD_PKT_LEN_MEAN_COL], expected, rtol=1e-4)

def test_zero_budget_changes_nothing():
    m, X_att, b = _setup(budget=0.0)
    X_adv, ok = evade(m, X_att, 0.5, b)
    pd.testing.assert_frame_equal(X_adv, X_att)
    assert not ok.any()

def test_evade_beats_a_simple_model():
    m, X_att, b = _setup(budget=0.5)
    _, ok = evade(m, X_att, 0.5, b)
    assert ok.mean() > 0.5   # padding raises the mean packet size past the rule