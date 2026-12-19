from pathlib import Path

import pandas as pd

from nids.evaluate import evaluate, false_alerts_per_day, threshold_at_fpr
from nids.features import feature_matrix
from nids.split import split_random
from nids.train import MODEL_NAMES, cap_benign, make_model, save_artifacts, score

MAIN_FPR = 0.01               # the main false-positive rate
TARGET_FPRS = (MAIN_FPR, 0.001)


# Experiment E1: how well does each model do on familiar traffic (attack types it has trained on)?
# df must already be cleaned and labeled. Returns one row per model and false-positive rate.
def run_e1(
    df: pd.DataFrame,
    out_dir: Path,
    model_dir: Path | None = None,
    models=MODEL_NAMES,
    include_dst_port: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    X, y, family = feature_matrix(df, include_dst_port=include_dst_port)
    s = split_random(X, y, family, seed=seed)

    # Only the training data is capped. Validation and test keep their natural mix of traffic.
    X_train, y_train = cap_benign(s.X_train, s.y_train, seed=seed)

    rows = []
    for name in models:
        print(f"Training {name} on {len(X_train):,} flows...", flush=True)
        model = make_model(name, seed=seed).fit(X_train, y_train)

        # Validation benign flows choose the threshold. Test flows are only used for the final grade.
        val_benign_scores = score(model, s.X_val[s.y_val == 0])
        test_scores = score(model, s.X_test)

        for target_fpr in TARGET_FPRS:
            threshold = threshold_at_fpr(val_benign_scores, target_fpr)
            metrics = evaluate(s.y_test, test_scores, threshold)
            rows.append({
                "model": name,
                "target_fpr": target_fpr,
                **metrics,   # copy in every metric from evaluate
                # Uses the rate we measured on test, not the rate we aimed for
                "false_alerts_per_day": false_alerts_per_day(metrics["fpr"]),
            })

            # Keep the trained model with its main (1%) threshold, for later tasks
            if model_dir is not None and target_fpr == MAIN_FPR:
                save_artifacts(model, threshold, list(X.columns), model_dir, name)

    results = pd.DataFrame(rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = "e1_results_dstport.csv" if include_dst_port else "e1_results.csv"
    results.to_csv(out_dir / filename, index=False)
    return results