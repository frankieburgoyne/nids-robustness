import time
from pathlib import Path

from nids.columns import LABEL_COL
from nids.load import sample_csvs_in_zip, to_parquet

ROOT = Path(__file__).resolve().parents[1]   # the repo folder
ZIP_PATH = ROOT / "data" / "raw" / "CSECICIDS2018_improved.zip"
OUT_PATH = ROOT / "data" / "cse2018_sample.parquet"

# Script to sample the huge 2018 zip into one small Parquet file


def main() -> None:
    start = time.time()
    df = sample_csvs_in_zip(ZIP_PATH)
    to_parquet(df, OUT_PATH)

    print(f"Rows: {len(df):,}")
    print(df[LABEL_COL].value_counts().to_string())
    print(f"\nDone in {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()