import pytest
from conftest import make_fake_flows
from nids.features import clean, add_labels, feature_matrix
from nids.split import split_random, split_leave_family_out

@pytest.fixture
def xyf():
    return feature_matrix(add_labels(clean(make_fake_flows(1000))))

def test_random_split_sizes(xyf):
    X, y, fam = xyf
    s = split_random(X, y, fam)
    assert abs(len(s.X_train) / len(X) - 0.70) < 0.02
    assert abs(len(s.X_val) / len(X) - 0.15) < 0.02
    assert abs(len(s.X_test) / len(X) - 0.15) < 0.02

def test_random_split_no_overlap(xyf):
    s = split_random(*xyf)
    a, b, c = set(s.X_train.index), set(s.X_val.index), set(s.X_test.index)
    assert not (a & b) and not (a & c) and not (b & c)

def test_leave_family_out_hides_family(xyf):
    X, y, fam = xyf
    s = split_leave_family_out(X, y, fam, held_out="DoS")
    assert "DoS" not in set(s.fam_train) | set(s.fam_val)
    assert (s.fam_test == "DoS").sum() == (fam == "DoS").sum()

def test_leave_family_out_unknown_family_raises(xyf):
    with pytest.raises(ValueError):
        split_leave_family_out(*xyf, held_out="Nope")