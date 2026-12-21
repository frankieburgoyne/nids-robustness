from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from nids.evaluate import detection_by_family, evaluate, false_alerts_per_day, threshold_at_fpr
from nids.features import feature_matrix
from nids.split import split_leave_family_out, split_random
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



# Experiment E2: does each model catch an attack family it has never seen?
# For each attack family: hide it from training, retrain, then check how much of it gets flagged.
def run_e2(
    df: pd.DataFrame,
    out_dir: Path,
    models=("rf", "xgb"),
    seed: int = 42,
) -> pd.DataFrame:
    X, y, family = feature_matrix(df)
    attack_families = sorted(f for f in family.unique() if f != "BENIGN")

    rows = []
    for held_out in attack_families:
        # The hidden family goes only into test. Training and validation never see it.
        s = split_leave_family_out(X, y, family, held_out=held_out, seed=seed)
        X_train, y_train = cap_benign(s.X_train, s.y_train, max_benign=300_000, seed=seed)

        for name in models:
            print(f"Hiding {held_out}: training {name} on {len(X_train):,} flows...", flush=True)
            model = make_model(name, seed=seed).fit(X_train, y_train)

            # Same rule as E1: the threshold comes from validation benign flows, at 1% false positives
            threshold = threshold_at_fpr(score(model, s.X_val[s.y_val == 0]), MAIN_FPR)

            # Share of each attack family flagged in test. We only keep the hidden one.
            caught = detection_by_family(s.fam_test, score(model, s.X_test), threshold)
            rows.append({
                "model": name,
                "held_out": held_out,
                "n_held_out": int((s.fam_test == held_out).sum()),  # small n = noisy rate
                "detection_rate": caught[held_out],
            })

    results = pd.DataFrame(rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "e2_results.csv", index=False)
    plot_e2(results, out_dir / "figures" / "e2_loao.png", models)
    return results


# Grouped bar chart: one group per hidden family, one bar per model
def plot_e2(results: pd.DataFrame, path: Path, models) -> None:
    table = results.pivot(index="held_out", columns="model", values="detection_rate")[list(models)]
    counts = results.groupby("held_out")["n_held_out"].first()

    x = np.arange(len(table))           # one slot per family
    width = 0.8 / len(models)           # the bars share 80% of each slot

    fig = Figure(figsize=(9, 4.5))      # Figure (not pyplot) never opens a window
    ax = fig.subplots()
    for i, name in enumerate(models):
        ax.bar(x - 0.4 + width * (i + 0.5), table[name], width, label=name)

    ax.set_xticks(x, [f"{fam}\n(n={counts[fam]:,})" for fam in table.index])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of hidden family caught")
    ax.set_title("E2: attack families the model never saw (1% false-positive rate)")
    ax.legend()
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)