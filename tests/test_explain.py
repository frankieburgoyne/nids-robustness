import pytest
from conftest import make_fake_flows
from nids import columns as C
from nids.features import clean, add_labels, feature_matrix
from nids.train import make_model
from nids.explain import global_importance, top_reasons

def _signal_model():
    X, _, _ = feature_matrix(add_labels(clean(make_fake_flows(500))))
    y = (X[C.FWD_PKTS_COL] > 25).astype(int)   # label depends on one feature
    return make_model("xgb").fit(X, y), X, y

def test_top_reason_finds_the_signal():
    m, X, y = _signal_model()
    reasons = top_reasons(m, X[y == 1].head(5), k=3)
    assert len(reasons) == 5 and all(len(r) == 3 for r in reasons)
    assert sum(r[0][0] == C.FWD_PKTS_COL for r in reasons) >= 4

def test_global_importance_covers_all_features():
    m, X, _ = _signal_model()
    imp = global_importance(m, X.head(200))
    assert set(imp.index) == set(X.columns) and imp.index[0] == C.FWD_PKTS_COL

def test_logreg_not_supported():
    X, y, _ = feature_matrix(add_labels(clean(make_fake_flows(200))))
    with pytest.raises(NotImplementedError):
        top_reasons(make_model("logreg").fit(X, y), X.head(2))