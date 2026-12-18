import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


# Find the cutoff where at most `fpr` of the benign flows score above it (0.01 means 1%)
def threshold_at_fpr(benign_scores: np.ndarray, fpr: float) -> float:
    if len(benign_scores) == 0:
        raise ValueError("Need at least one benign score to set a threshold")
    if not 0 <= fpr < 1:
        raise ValueError(f"fpr must be at least 0 and below 1, got {fpr}")

    # Lowest to highest, so the most attack-looking benign flows are at the end
    ordered = np.sort(benign_scores)

    # How many false alarms we can accept. int() rounds down, so we never go over the limit.
    allowed = int(fpr * len(ordered))

    # Skip that many scores from the top. The next one down is the threshold.
    return float(ordered[len(ordered) - 1 - allowed])


# Divide, but give NaN ("can't be computed") instead of crashing when the bottom is 0
def _ratio(top: int, bottom: int) -> float:
    return float(top / bottom) if bottom > 0 else float("nan")


# The report card for one model at one threshold
def evaluate(y_true, scores, threshold: float) -> dict[str, float]:
    is_attack = np.asarray(y_true) == 1
    scores = np.asarray(scores)
    flagged = scores > threshold

    n_attack = int(is_attack.sum())
    n_benign = int((~is_attack).sum())

    caught = int((flagged & is_attack).sum())         # attacks we flagged
    false_alarms = int((flagged & ~is_attack).sum())  # benign flows we flagged
    missed = n_attack - caught                        # attacks we did not flag

    if n_attack > 0:
        # F1 is one number that mixes precision and detection rate
        f1 = _ratio(2 * caught, 2 * caught + false_alarms + missed)
        # PR-AUC judges the scores across every possible threshold, not just ours
        pr_auc = float(average_precision_score(is_attack, scores))
    else:
        f1 = float("nan")
        pr_auc = float("nan")

    return {
        "detection_rate": _ratio(caught, n_attack),
        "fpr": _ratio(false_alarms, n_benign),
        "precision": _ratio(caught, caught + false_alarms),
        "f1": f1,
        "pr_auc": pr_auc,
        "n_attack": n_attack,
        "n_benign": n_benign,
    }


# Turn a false-positive rate into the number of false alerts someone would see each day
def false_alerts_per_day(fpr: float, benign_flows_per_day: int = 1_000_000) -> float:
    return fpr * benign_flows_per_day


# The fraction of flows flagged in each attack family (benign is left out)
def detection_by_family(family: pd.Series, scores: np.ndarray, threshold: float) -> pd.Series:
    names = np.asarray(family)
    flagged = pd.Series(np.asarray(scores) > threshold)
    attack = names != "BENIGN"

    # The average of True/False values is the fraction that are True
    return flagged[attack].groupby(names[attack]).mean()