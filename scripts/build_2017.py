from pathlib import Path

from nids.columns import LABEL_COL
from nids.load import load_csvs, to_parquet

ROOT = Path(__file__).resolve().parents[1]   # the repo folder
RAW_DIR = ROOT / "data" / "raw" / "cicids2017"
OUT_PATH = ROOT / "data" / "cicids2017.parquet"

# Script to build the CICIDS 2017 dataset into a single Parquet file

def main() -> None:
    paths = sorted(RAW_DIR.glob("*.csv"))
    print(f"Found {len(paths)} CSV files")

    df = load_csvs(paths)
    to_parquet(df, OUT_PATH)

    print(f"Rows: {len(df):,}")
    print(df[LABEL_COL].value_counts())


if __name__ == "__main__":
    main()