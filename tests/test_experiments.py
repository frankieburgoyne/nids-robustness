from conftest import make_fake_flows
from nids.features import clean, add_labels
from nids.experiments import run_e1

def test_run_e1_smoke(tmp_path):
    df = add_labels(clean(make_fake_flows(600)))
    res = run_e1(df, tmp_path)
    assert len(res) == 6 and (tmp_path / "e1_results.csv").exists()