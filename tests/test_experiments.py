from conftest import make_fake_flows
from nids.features import clean, add_labels
from nids.experiments import run_e1, run_e2, run_e4, run_e5

def test_run_e1_smoke(tmp_path):
    df = add_labels(clean(make_fake_flows(600)))
    res = run_e1(df, tmp_path)
    assert len(res) == 6 and (tmp_path / "e1_results.csv").exists()

def test_run_e2_smoke(tmp_path):
    df = add_labels(clean(make_fake_flows(600)))
    n_families = df.loc[df["family"] != "BENIGN", "family"].nunique()
    res = run_e2(df, tmp_path)
    assert len(res) == 2 * n_families
    assert (tmp_path / "e2_results.csv").exists()
    assert (tmp_path / "figures" / "e2_loao.png").exists()

def test_run_e4_smoke(tmp_path):
    df = add_labels(clean(make_fake_flows(600)))
    assert len(run_e4(df, tmp_path)) == 6
    assert (tmp_path / "e4_results.csv").exists()
    assert (tmp_path / "figures" / "e4_evasion.png").exists()

def test_run_e5_smoke(tmp_path):
    df = add_labels(clean(make_fake_flows(600)))
    res = run_e5(df, tmp_path)
    assert list(res["version"]) == ["before", "after"]
    assert (tmp_path / "e5_results.csv").exists()