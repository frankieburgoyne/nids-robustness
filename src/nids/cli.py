import argparse
import sys

import pandas as pd

from nids.columns import IDENTIFIER_COLS
from nids.explain import top_reasons
from nids.features import clean
from nids.load import load_csvs
from nids.train import load_artifacts, score


# Our own error type, so main() can catch exactly this problem and nothing else
class MissingColumnsError(ValueError):
    pass


# Score every flow and explain the ones that get flagged. Returns one row per flow.
def scan_dataframe(df: pd.DataFrame, model, threshold: float, features: list[str], k: int = 3) -> pd.DataFrame:
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise MissingColumnsError(f"missing columns: {', '.join(missing)}")

    # Number the rows 0, 1, 2, ... so we can match flows back to their IDs after skipping some
    df = df.reset_index(drop=True)

    # Pick the model's columns, in the order it was trained on. Text that isn't a number becomes blank.
    X = df[features].apply(pd.to_numeric, errors="coerce")

    # Skip rows with blank or infinite values. Keep duplicates: every flow deserves an answer.
    X = clean(X, drop_duplicates=False)
    skipped = len(df) - len(X)
    if skipped > 0:
        print(f"Skipped {skipped:,} rows with blank, infinite or non-number values")

    # Start the output with whichever ID columns the file has, so an analyst can find the flow
    id_cols = [col for col in IDENTIFIER_COLS if col in df.columns]
    result = df.loc[X.index, id_cols].copy()

    # Models crash on zero rows, so only score when there is something to score
    result["score"] = score(model, X) if len(X) > 0 else 0.0
    flagged = result["score"] > threshold
    result["verdict"] = flagged.map({True: "attack", False: "benign"})

    # Reasons are only for flagged flows. Benign flows keep blanks.
    reasons = top_reasons(model, X[flagged], k) if flagged.any() else []
    for n in range(k):
        # Only a push above 0 is a reason to call it an attack
        texts = [f"{r[n][0]} ({r[n][1]:+.3g})" if n < len(r) and r[n][1] > 0 else "" for r in reasons]
        column = pd.Series("", index=result.index, dtype=object)
        column[flagged] = texts
        result[f"reason_{n + 1}"] = column

    return result


# Describe the command: nids scan INPUT.csv --model-dir models --model xgb --out alerts.csv
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nids", description="ML network intrusion detector")
    commands = parser.add_subparsers(dest="command", required=True)

    scan = commands.add_parser("scan", help="score the flows in a CSV and explain the alerts")
    scan.add_argument("input", help="CSV of network flows")
    scan.add_argument("--model-dir", default="models", help="folder with the saved models")
    # logreg is left out because explain.py can only explain tree models
    scan.add_argument("--model", default="xgb", choices=["rf", "xgb"], help="which model to use")
    scan.add_argument("--out", default="alerts.csv", help="where to save the results")
    return parser


# Runs when you type "nids". Returns 0 if it worked, 1 if a file wasn't found, 2 if columns are missing.
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        model, threshold, features = load_artifacts(args.model_dir, args.model)
        df = load_csvs([args.input])
        result = scan_dataframe(df, model, threshold, features)
    except MissingColumnsError as error:
        print(error)
        return 2
    except FileNotFoundError as error:
        print(f"File not found: {error.filename}")
        return 1

    result.to_csv(args.out, index=False)
    n_attacks = (result["verdict"] == "attack").sum()
    print(f"Scanned {len(result):,} flows, flagged {n_attacks:,} as attacks. Saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())