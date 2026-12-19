import argparse
from pathlib import Path

from nids.experiments import run_e1
from nids.features import add_labels, clean
from nids.load import read_parquet

ROOT = Path(__file__).resolve().parents[1]   # the repo folder
DATA_PATH = ROOT / "data" / "cicids2017.parquet"

# Script to run experiment E1 (familiar traffic) on the real 2017 data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run experiment E1: familiar traffic")
    parser.add_argument("--include-dst-port", action="store_true",
                        help="also give the models the destination port")
    args = parser.parse_args()

    print("Loading, cleaning and labeling...", flush=True)
    df = add_labels(clean(read_parquet(DATA_PATH)))

    # Only save the normal models. The port run is a comparison and must not overwrite them.
    model_dir = None if args.include_dst_port else ROOT / "models"
    results = run_e1(df, ROOT / "reports", model_dir=model_dir,
                    include_dst_port=args.include_dst_port)

    print(results.round(4).to_string(index=False))

    # Leakage check: almost perfect at 0.1% false positives is suspicious until proven otherwise
    strict = results[results["target_fpr"] == 0.001]
    suspicious = strict.loc[strict["detection_rate"] >= 0.999, "model"].tolist()
    if suspicious:
        print(f"\nCHECK FOR LEAKAGE: {suspicious} caught 99.9% or more of attacks at 0.1% FPR")


if __name__ == "__main__":
    main()