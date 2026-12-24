from conftest import make_fake_flows
from nids.features import clean, add_labels
from nids.experiments import run_e1, run_e2, run_e3, run_e4, run_e5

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

def test_run_e3_smoke(tmp_path):
    df17 = add_labels(clean(make_fake_flows(600)))
    df18 = add_labels(clean(make_fake_flows(600, seed=1)))
    res = run_e3(df17, df18, tmp_path, min_rows=20)
    n_families = df18.loc[df18["family"] != "BENIGN", "family"].nunique()
    assert len(res) == 2 * n_families
    assert res["fpr_2018"].between(0, 1).all()
    assert (tmp_path / "e3_results.csv").exists()

def test_run_e3_skips_small_and_unshared_families(tmp_path):
    df17 = add_labels(clean(make_fake_flows(600)))
    df18 = add_labels(clean(make_fake_flows(600, seed=1)))
    df17 = df17[df17["family"] != "PortScan"]                             # not in 2017
    ddos = df18.index[df18["family"] == "DDoS"]
    df18 = df18.drop(ddos[5:])                                            # only 5 left in 2018
    res = run_e3(df17, df18, tmp_path, models=("xgb",), min_rows=20)
    assert set(res["family"]) == {"BruteForce", "DoS"}