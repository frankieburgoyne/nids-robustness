import numpy as np
import pandas as pd
from nids.evaluate import threshold_at_fpr, evaluate, false_alerts_per_day, detection_by_family

def test_threshold_hits_target_fpr():
    benign = np.linspace(0, 1, 10_001)
    t = threshold_at_fpr(benign, 0.01)
    assert 0.009 <= (benign > t).mean() <= 0.01

def test_evaluate_hand_example():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([.1, .2, .3, .9, .8, .7, .2, .95])
    r = evaluate(y, s, threshold=0.5)
    assert r["detection_rate"] == 0.75   # 3 of 4 attacks above 0.5
    assert r["fpr"] == 0.25              # 1 of 4 benign above 0.5
    assert r["precision"] == 0.75        # 3 true alarms out of 4 alarms

def test_false_alerts_per_day():
    assert false_alerts_per_day(0.01) == 10_000
    assert false_alerts_per_day(0.001) == 1_000

def test_evaluate_no_attacks():
    r = evaluate(np.zeros(5), np.linspace(0, 1, 5), 0.5)
    assert np.isnan(r["detection_rate"]) and np.isnan(r["pr_auc"])

def test_detection_by_family():
    fam = pd.Series(["BENIGN", "DoS", "DoS", "PortScan"])
    out = detection_by_family(fam, np.array([.9, .9, .1, .9]), 0.5)
    assert out["DoS"] == 0.5 and out["PortScan"] == 1.0 and "BENIGN" not in out