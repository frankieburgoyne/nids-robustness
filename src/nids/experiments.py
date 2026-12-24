from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from nids.attack import controllable_features, evade, feature_budgets
from nids.defend import adversarial_augment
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

    # Train one model and pick its threshold from validation benign flows, the same way E1 does
def _fit_with_threshold(name: str, X_train, y_train, s, seed: int):
    model = make_model(name, seed=seed).fit(X_train, y_train)
    threshold = threshold_at_fpr(score(model, s.X_val[s.y_val == 0]), MAIN_FPR)
    return model, threshold


# How far each controllable feature may go up, measured from the benign training flows
def _training_budgets(X_train, y_train, budget: float) -> pd.Series:
    cols = controllable_features(list(X_train.columns))
    return feature_budgets(X_train[y_train == 0], cols, budget)


# Pick up to n attack flows from the test set
def _sample_test_attacks(s, n: int, seed: int) -> pd.DataFrame:
    attacks = s.X_test[s.y_test == 1]
    return attacks.sample(min(n, len(attacks)), random_state=seed)


# Of the attacks the model catches, what share gets past it once disguised?
# Returns that share and how many attacks were caught to begin with.
def _evasion_rate(model, X_attack, threshold: float, budgets: pd.Series, seed: int) -> tuple[float, int]:
    # Attacks that were already missed don't count as wins for the disguise
    detected = X_attack[score(model, X_attack) > threshold]
    if len(detected) == 0:
        return float("nan"), 0

    _, success = evade(model, detected, threshold, budgets, seed=seed)
    return float(success.mean()), len(detected)


# Experiment E4: how many caught attacks can get past the detector by disguising themselves?
def run_e4(
    df: pd.DataFrame,
    out_dir: Path,
    models=("rf", "xgb"),
    budgets=(0.05, 0.10, 0.20),
    n_attack: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    # Same split, cap and seed as E1, so these are the same models as in E1
    X, y, family = feature_matrix(df)
    s = split_random(X, y, family, seed=seed)
    X_train, y_train = cap_benign(s.X_train, s.y_train, seed=seed)
    X_attack = _sample_test_attacks(s, n_attack, seed)

    rows = []
    for name in models:
        print(f"Training {name} on {len(X_train):,} flows...", flush=True)
        model, threshold = _fit_with_threshold(name, X_train, y_train, s, seed)

        for budget in budgets:
            print(f"Attacking {name} with a {budget:.0%} budget...", flush=True)
            limits = _training_budgets(X_train, y_train, budget)
            rate, n_detected = _evasion_rate(model, X_attack, threshold, limits, seed)
            rows.append({
                "model": name,
                "budget": budget,
                "n_detected": n_detected,
                "evasion_rate": rate,
            })

    results = pd.DataFrame(rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "e4_results.csv", index=False)
    plot_e4(results, out_dir / "figures" / "e4_evasion.png")
    return results


# Line chart: evasion rate as the budget grows, one line per model
def plot_e4(results: pd.DataFrame, path: Path) -> None:
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    for name, group in results.groupby("model"):
        ax.plot(group["budget"] * 100, group["evasion_rate"] * 100, marker="o", label=name)

    ax.set_xticks(sorted(results["budget"].unique() * 100))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Budget (% of the normal benign range)")
    ax.set_ylabel("Caught attacks that got past (%)")
    ax.set_title("E4: disguised attacks (1% false-positive rate)")
    ax.legend()
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)

# Repeat E2 for one model, with and without the defense. Returns one row per hidden family.
def _e2_before_and_after(X, y, family, name: str, budget: float, seed: int) -> pd.DataFrame:
    rows = []
    for held_out in sorted(f for f in family.unique() if f != "BENIGN"):
        print(f"Hiding {held_out}: training {name} before and after the defense...", flush=True)
        s = split_leave_family_out(X, y, family, held_out=held_out, seed=seed)
        X_train, y_train = cap_benign(s.X_train, s.y_train, max_benign=300_000, seed=seed)
        X_hidden = s.X_test[s.fam_test == held_out]

        before, before_threshold = _fit_with_threshold(name, X_train, y_train, s, seed)

        # The disguised flows come from this training set only, so the hidden family stays hidden
        limits = _training_budgets(X_train, y_train, budget)
        X_aug, y_aug = adversarial_augment(before, X_train, y_train, limits, before_threshold, seed=seed)
        after, after_threshold = _fit_with_threshold(name, X_aug, y_aug, s, seed)

        rows.append({
            "model": name,
            "held_out": held_out,
            "before": float((score(before, X_hidden) > before_threshold).mean()),
            "after": float((score(after, X_hidden) > after_threshold).mean()),
        })
    return pd.DataFrame(rows)


# Experiment E5: does training on disguised attacks help? And does it also help with never-seen attacks?
def run_e5(
    df: pd.DataFrame,
    out_dir: Path,
    models=("xgb",),
    seed: int = 42,
) -> pd.DataFrame:
    budget = 0.10
    X, y, family = feature_matrix(df)
    s = split_random(X, y, family, seed=seed)
    X_train, y_train = cap_benign(s.X_train, s.y_train, seed=seed)
    limits = _training_budgets(X_train, y_train, budget)
    X_attack = _sample_test_attacks(s, 2000, seed)   # the same flows E4 used

    rows = []
    family_tables = []
    for name in models:
        print(f"Training {name} before and after the defense...", flush=True)
        before, before_threshold = _fit_with_threshold(name, X_train, y_train, s, seed)
        X_aug, y_aug = adversarial_augment(before, X_train, y_train, limits, before_threshold, seed=seed)
        # The new model gets its own threshold, so both versions aim for 1% false positives
        after, after_threshold = _fit_with_threshold(name, X_aug, y_aug, s, seed)

        by_family = _e2_before_and_after(X, y, family, name, budget, seed)
        family_tables.append(by_family)

        for version, model, threshold in (
            ("before", before, before_threshold),
            ("after", after, after_threshold),
        ):
            metrics = evaluate(s.y_test, score(model, s.X_test), threshold)
            # Attack each version from scratch, so the new model faces disguises made for it
            rate, _ = _evasion_rate(model, X_attack, threshold, limits, seed)
            rows.append({
                "model": name,
                "version": version,
                "clean_detection": metrics["detection_rate"],
                "fpr": metrics["fpr"],
                "evasion_rate_0.10": rate,
                "loao_mean_detection": by_family[version].mean(),
            })

    results = pd.DataFrame(rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "e5_results.csv", index=False)
    # The average can hide one family going up and another going down, so save each family too
    pd.concat(family_tables).to_csv(out_dir / "e5_by_family.csv", index=False)
    return results

# Experiment E3: does a detector built on the 2017 network still work on the 2018 one?
# Both tables must already be cleaned and labeled. Returns one row per model and shared attack family.
def run_e3(
    df17: pd.DataFrame,
    df18: pd.DataFrame,
    out_dir: Path,
    models=("rf", "xgb"),
    seed: int = 42,
    min_rows: int = 200,
) -> pd.DataFrame:
    # Same split, cap and seed as E1, so these are the same models as in E1
    X, y, family = feature_matrix(df17)
    s = split_random(X, y, family, seed=seed)
    X_train, y_train = cap_benign(s.X_train, s.y_train, seed=seed)

    X18, y18, family18 = feature_matrix(df18)
    X18 = X18[X.columns]   # same columns, in the order the models were trained on

    # Only grade families the model trained on, with enough 2018 flows to trust the percentage
    counts = family18[y18 == 1].value_counts()
    shared = [f for f in sorted(counts.index) if counts[f] >= min_rows and (s.fam_train == f).any()]

    rows = []
    for name in models:
        print(f"Training {name} on {len(X_train):,} flows from 2017...", flush=True)
        # The threshold comes from 2017 only. 2018 is never used to choose anything.
        model, threshold = _fit_with_threshold(name, X_train, y_train, s, seed)

        print(f"Testing {name} on {len(X18):,} flows from 2018...", flush=True)
        scores17 = score(model, s.X_test)
        scores18 = score(model, X18)
        fpr17 = evaluate(s.y_test, scores17, threshold)["fpr"]
        fpr18 = evaluate(y18, scores18, threshold)["fpr"]
        caught17 = detection_by_family(s.fam_test, scores17, threshold)
        caught18 = detection_by_family(family18, scores18, threshold)

        for fam in shared:
            rows.append({
                "model": name,
                "fpr_2017": fpr17,       # the false-alarm rate belongs to the model, so it repeats on each row
                "fpr_2018": fpr18,
                "family": fam,
                "n_2018": int(counts[fam]),
                "detection_2017": caught17[fam],
                "detection_2018": caught18[fam],
            })

    results = pd.DataFrame(rows)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "e3_results.csv", index=False)
    return results