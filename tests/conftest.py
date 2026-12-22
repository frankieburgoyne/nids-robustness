import numpy as np
import pandas as pd
import pytest
from nids import columns as C

LABELS = ["BENIGN"] * 6 + ["DoS Hulk", "PortScan", "FTP-Patator", "DDoS"]

def make_fake_flows(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: [f"{col}-{i}" for i in range(n)] for col in C.IDENTIFIER_COLS})
    df[C.DST_PORT_COL] = rng.integers(1, 65536, n)
    df[C.FLOW_DURATION_COL] = rng.uniform(1e3, 1e7, n)
    df[C.FWD_PKTS_COL] = rng.integers(1, 50, n).astype(float)
    df[C.BWD_PKTS_COL] = rng.integers(1, 50, n).astype(float)
    df[C.FWD_BYTES_COL] = df[C.FWD_PKTS_COL] * rng.uniform(40, 1500, n)
    df[C.BWD_BYTES_COL] = df[C.BWD_PKTS_COL] * rng.uniform(40, 1500, n)
    dur_s = df[C.FLOW_DURATION_COL] / 1e6
    df[C.FLOW_BYTES_S_COL] = (df[C.FWD_BYTES_COL] + df[C.BWD_BYTES_COL]) / dur_s
    df[C.FLOW_PKTS_S_COL] = (df[C.FWD_PKTS_COL] + df[C.BWD_PKTS_COL]) / dur_s
    df[C.FWD_PKTS_S_COL] = df[C.FWD_PKTS_COL] / dur_s
    df[C.FWD_PKT_LEN_MEAN_COL] = df[C.FWD_BYTES_COL] / df[C.FWD_PKTS_COL]
    df[C.BWD_PKT_LEN_MEAN_COL] = df[C.BWD_BYTES_COL] / df[C.BWD_PKTS_COL]
    df[C.LABEL_COL] = rng.choice(LABELS, n)
    df[C.ATTEMPTED_COL] = -1
    return df

@pytest.fixture
def fake_flows() -> pd.DataFrame:
    return make_fake_flows()

@pytest.fixture
def trained_artifacts(tmp_path):
    from nids.features import clean, add_labels, feature_matrix
    from nids.train import make_model, save_artifacts
    X, y, _ = feature_matrix(add_labels(clean(make_fake_flows(300))))
    save_artifacts(make_model("xgb").fit(X, y), 0.5, list(X.columns), tmp_path, "xgb")
    return tmp_path, list(X.columns)