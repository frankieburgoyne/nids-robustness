import numpy as np

from nids import columns as C

FAMILY_MAP = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS Slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "Portscan": "PortScan",
    "PortScan": "PortScan",
    "Infiltration - Portscan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack",
    "Web Attack - XSS": "WebAttack",
    "Web Attack - SQL Injection": "WebAttack",
    "Botnet": "Botnet",
    "Infiltration": "Other",
    "Heartbleed": "Other",
    "DoS Hulk - Attempted": "DoS",
    "DoS GoldenEye - Attempted": "DoS",
    "DoS Slowloris - Attempted": "DoS",
    "DoS Slowhttptest - Attempted": "DoS",
    "Web Attack - Brute Force - Attempted": "WebAttack",
    "Web Attack - XSS - Attempted": "WebAttack",
    "Web Attack - SQL Injection - Attempted": "WebAttack",
    "FTP-Patator - Attempted": "BruteForce",
    "SSH-Patator - Attempted": "BruteForce",
    "Botnet - Attempted": "Botnet",
    "Infiltration - Attempted": "Other",
    # The 2018 data names its attacks differently
    "DDoS-HOIC": "DDoS",
    "DDoS-LOIC-HTTP": "DDoS",
    "DDoS-LOIC-UDP": "DDoS",
    "DDoS-LOIC-UDP - Attempted": "DDoS",
    "Botnet Ares": "Botnet",
    "Botnet Ares - Attempted": "Botnet",
    "SSH-BruteForce": "BruteForce",
    "FTP-BruteForce - Attempted": "BruteForce",
    "Infiltration - NMAP Portscan": "PortScan",
    "Infiltration - Communication Victim Attacker": "Other",
    "Infiltration - Dropbox Download": "Other",
    "Infiltration - Dropbox Download - Attempted": "Other",
    "Web Attack - SQL": "WebAttack",
    "Web Attack - SQL - Attempted": "WebAttack",
}

# remove rows with NaN or Inf in any number column, and optionally drop duplicates ignoring ID columns
def clean(df, drop_duplicates=True):
    # Turn infinity into blank (NaN)
    df = df.replace([np.inf, -np.inf], np.nan)

    # Drop rows with a blank in any number column
    number_cols = df.select_dtypes("number").columns
    df = df.dropna(subset=number_cols)

    # Drop repeated rows, ignoring ID columns and destination port when comparing.
    # The model never sees the port, so rows that differ only by port are twins to it.
    if drop_duplicates:
        ignore_cols = C.IDENTIFIER_COLS + [C.DST_PORT_COL]
        compare_cols = [col for col in df.columns if col not in ignore_cols]
        df = df.drop_duplicates(subset=compare_cols)
    return df

# Add "family" and "is_attack" columns based on the label and attempted columns. Attempted attacks are considered benign.
def add_labels(df):
    df = df.copy()

    # Look up each label's family; labels not in FAMILY_MAP come back blank
    family = df[C.LABEL_COL].map(FAMILY_MAP)
    unknown = df.loc[family.isna(), C.LABEL_COL].unique()
    if len(unknown) > 0:
        raise ValueError(f"Labels missing from FAMILY_MAP: {list(unknown)}")

    # Attempted attacks count as benign
    attempted = df[C.ATTEMPTED_COL] != -1
    family[attempted] = "BENIGN"

    df["family"] = family
    df["is_attack"] = (family != "BENIGN").astype(int)
    return df

# Remove identifier and label columns, returning X, y, and family. Helps prepare a DataFrame for ML training. Optionally include the destination port as a feature.
def feature_matrix(df, include_dst_port=False):

    drop_cols = C.IDENTIFIER_COLS + [C.LABEL_COL, C.ATTEMPTED_COL, "is_attack", "family"]
    if not include_dst_port:
        drop_cols = drop_cols + [C.DST_PORT_COL]

    X = df.drop(columns=drop_cols).select_dtypes("number")
    return X, df["is_attack"], df["family"]