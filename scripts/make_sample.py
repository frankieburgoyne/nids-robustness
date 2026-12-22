from pathlib import Path

from nids.features import add_labels, clean, feature_matrix
from nids.load import read_parquet
from nids.split import split_random

ROOT = Path(__file__).resolve().parents[1]   # the repo folder
DATA_PATH = ROOT / "data" / "cicids2017.parquet"
OUT_PATH = ROOT / "data" / "sample_flows.csv"

# Script to save 1,000 real test flows for trying out "nids scan"


def main() -> None:
    print("Loading, cleaning and labeling...", flush=True)
    df = add_labels(clean(read_parquet(DATA_PATH)))
    X, y, family = feature_matrix(df)

    # Same split and seed as E1, so the saved models never trained on these flows
    s = split_random(X, y, family, seed=42)
    rows = s.X_test.sample(1_000, random_state=42).index

    # Keep the original columns, without the two that add_labels made
    sample = df.loc[rows].drop(columns=["family", "is_attack"])
    sample.to_csv(OUT_PATH, index=False)

    print(f"Saved {len(sample):,} flows to {OUT_PATH}")
    print(f"Real attacks in the sample: {df.loc[rows, 'is_attack'].sum()}")


if __name__ == "__main__":
    main()