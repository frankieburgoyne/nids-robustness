import time
from pathlib import Path

from nids.experiments import run_e3
from nids.features import add_labels, clean
from nids.load import read_parquet

ROOT = Path(__file__).resolve().parents[1]   # the repo folder
DATA_2017 = ROOT / "data" / "cicids2017.parquet"
DATA_2018 = ROOT / "data" / "cse2018_sample.parquet"

# Script to run experiment E3 (train on the 2017 network, test on the 2018 one)


def main() -> None:
    start = time.time()
    print("Loading, cleaning and labeling...", flush=True)
    df17 = add_labels(clean(read_parquet(DATA_2017)))
    df18 = add_labels(clean(read_parquet(DATA_2018)))
    print(f"2018 flows after cleaning: {len(df18):,}")
    print(df18["family"].value_counts().to_string())

    results = run_e3(df17, df18, ROOT / "reports")
    print(results.round(4).to_string(index=False))
    print(f"\nDone in {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()