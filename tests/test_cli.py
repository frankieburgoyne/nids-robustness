import pandas as pd
from conftest import make_fake_flows
from nids.cli import main

def _run(tmp_path, df, model_dir):
    src, out = tmp_path / "in.csv", tmp_path / "alerts.csv"
    df.to_csv(src, index=False)
    code = main(["scan", str(src), "--model-dir", str(model_dir), "--model", "xgb", "--out", str(out)])
    return code, out

def test_scan_writes_alerts(tmp_path, trained_artifacts):
    model_dir, _ = trained_artifacts
    code, out = _run(tmp_path, make_fake_flows(50, seed=1), model_dir)
    res = pd.read_csv(out)
    assert code == 0 and len(res) == 50
    assert {"score", "verdict", "reason_1", "reason_2", "reason_3"} <= set(res.columns)

def test_scan_ignores_column_order(tmp_path, trained_artifacts):
    model_dir, _ = trained_artifacts
    df = make_fake_flows(50, seed=1)
    _, out1 = _run(tmp_path, df, model_dir)
    a = pd.read_csv(out1)["score"]
    _, out2 = _run(tmp_path, df[df.columns[::-1]], model_dir)
    assert (pd.read_csv(out2)["score"] - a).abs().max() < 1e-6

def test_scan_missing_column(tmp_path, trained_artifacts, capsys):
    model_dir, features = trained_artifacts
    code, _ = _run(tmp_path, make_fake_flows(10).drop(columns=[features[0]]), model_dir)
    assert code == 2 and features[0] in capsys.readouterr().out

def test_scan_empty_csv(tmp_path, trained_artifacts):
    model_dir, _ = trained_artifacts
    code, out = _run(tmp_path, make_fake_flows(10).head(0), model_dir)
    assert code == 0 and len(pd.read_csv(out)) == 0