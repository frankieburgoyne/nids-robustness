from conftest import make_fake_flows
from nids.features import clean, add_labels, feature_matrix
from nids.train import make_model
from nids.attack import controllable_features, feature_budgets
from nids.defend import adversarial_augment

def test_augment_adds_labeled_attack_rows():
    X, y, _ = feature_matrix(add_labels(clean(make_fake_flows(400))))
    m = make_model("xgb").fit(X, y)
    b = feature_budgets(X[y == 0], controllable_features(list(X.columns)), 0.10)
    Xa, ya = adversarial_augment(m, X, y, b, 0.5, n=30)
    n_new = min(30, int((y == 1).sum()))
    assert len(Xa) == len(X) + n_new and (ya.iloc[-n_new:] == 1).all()
    assert Xa.iloc[: len(X)].equals(X)