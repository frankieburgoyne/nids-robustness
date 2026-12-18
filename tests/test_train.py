import numpy as np
import pytest
from conftest import make_fake_flows
from nids.features import clean, add_labels, feature_matrix
from nids.train import MODEL_NAMES, make_model, score, cap_benign, save_artifacts, load_artifacts

def _xy(n=300):
    X, y, _ = feature_matrix(add_labels(clean(make_fake_flows(n))))
    return X, y

@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_fit_and_score(name):
    X, y = _xy()
    s = score(make_model(name).fit(X, y), X)
    assert s.shape == (len(X),) and ((s >= 0) & (s <= 1)).all()

def test_unknown_model_raises():
    with pytest.raises(ValueError):
        make_model("svm")

def test_cap_benign_keeps_all_attacks():
    X, y = _xy(1000)
    Xc, yc = cap_benign(X, y, max_benign=100)
    assert (yc == 0).sum() == 100 and (yc == 1).sum() == (y == 1).sum()

def test_artifacts_roundtrip(tmp_path):
    X, y = _xy()
    m = make_model("xgb").fit(X, y)
    save_artifacts(m, 0.42, list(X.columns), tmp_path, "xgb")
    m2, t, feats = load_artifacts(tmp_path, "xgb")
    assert t == 0.42 and feats == list(X.columns)
    assert np.allclose(score(m2, X), score(m, X))