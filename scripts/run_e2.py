import time
from pathlib import Path

from nids.experiments import run_e2
from nids.features import add_labels, clean
from nids.load import read_parquet

ROOT = Path(__file__).resolve().parents[1]   # the repo folder
DATA_PATH = ROOT / "data" / "cicids2017.parquet"

# Script to run experiment E2 (attack families the model has never seen) on the real 2017 data


def main() -> None:
    start = time.time()
    print("Loading, cleaning and labeling...", flush=True)
    df = add_labels(clean(read_parquet(DATA_PATH)))

    results = run_e2(df, ROOT / "reports")
    print(results.round(4).to_string(index=False))
    print(f"\nDone in {(time.time() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()