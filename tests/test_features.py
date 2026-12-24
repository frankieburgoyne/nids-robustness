import numpy as np
import pandas as pd
import pytest
from nids import columns as C
from nids.features import FAMILY_MAP, clean, add_labels, feature_matrix

def test_clean_removes_inf_and_nan(fake_flows):
    df = fake_flows.copy()
    df.loc[0, C.FLOW_BYTES_S_COL] = np.inf
    df.loc[1, C.FLOW_PKTS_S_COL] = np.nan
    out = clean(df)
    assert len(out) == len(df) - 2
    assert np.isfinite(out.select_dtypes("number").to_numpy()).all()

def test_clean_drops_duplicates_ignoring_identifiers(fake_flows):
    dup = fake_flows.iloc[[5]].copy()
    dup[C.IDENTIFIER_COLS[0]] = "a-different-id"
    df = pd.concat([fake_flows, dup], ignore_index=True)
    assert len(clean(df)) == len(fake_flows)

def test_clean_keeps_duplicates_when_asked(fake_flows):
    df = pd.concat([fake_flows, fake_flows.iloc[[5]]], ignore_index=True)
    assert len(clean(df, drop_duplicates=False)) == len(df)

def test_attempted_flows_are_benign(fake_flows):
    df = fake_flows.copy()
    df.loc[0, C.LABEL_COL] = "DoS Hulk"
    df.loc[0, C.ATTEMPTED_COL] = 1
    out = add_labels(df)
    assert out.loc[0, "is_attack"] == 0 and out.loc[0, "family"] == "BENIGN"

def test_families_mapped(fake_flows):
    out = add_labels(fake_flows)
    assert set(out["family"]) <= set(FAMILY_MAP.values())
    assert (out.loc[out["family"] != "BENIGN", "is_attack"] == 1).all()

def test_unknown_label_raises(fake_flows):
    df = fake_flows.copy()
    df.loc[0, C.LABEL_COL] = "Totally New Attack"
    with pytest.raises(ValueError, match="Totally New Attack"):
        add_labels(df)

def test_feature_matrix_has_no_identifiers_or_labels(fake_flows):
    X, y, fam = feature_matrix(add_labels(clean(fake_flows)))
    banned = set(C.IDENTIFIER_COLS) | {C.LABEL_COL, C.ATTEMPTED_COL, "is_attack", "family", C.DST_PORT_COL}
    assert banned.isdisjoint(X.columns)
    assert len(X) == len(y) == len(fam)

def test_feature_matrix_can_include_dst_port(fake_flows):
    X, _, _ = feature_matrix(add_labels(clean(fake_flows)), include_dst_port=True)
    assert C.DST_PORT_COL in X.columns

def test_clean_drops_rows_that_differ_only_by_port(fake_flows):
    twin = fake_flows.iloc[[0]].copy()
    twin[C.DST_PORT_COL] = twin[C.DST_PORT_COL] + 1
    df = pd.concat([fake_flows, twin], ignore_index=True)
    assert len(clean(df)) == len(fake_flows)

def test_2018_labels_are_mapped(fake_flows):
    df = fake_flows.head(3).copy()
    df[C.LABEL_COL] = ["DDoS-HOIC", "SSH-BruteForce", "Infiltration - NMAP Portscan"]
    assert list(add_labels(df)["family"]) == ["DDoS", "BruteForce", "PortScan"]