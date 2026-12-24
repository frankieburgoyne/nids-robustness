import numpy as np
import pandas as pd

from nids import columns as C
from nids.train import score


# Which of these columns can the attacker change?
def controllable_features(columns: list[str]) -> list[str]:
    return [col for col in C.CONTROLLABLE_COLS if col in columns]


# The most each feature may go up: a share of its normal benign range.
# The range runs from the 1st to the 99th percentile, so a few extreme flows can't stretch it.
def feature_budgets(X_benign: pd.DataFrame, cols: list[str], budget: float) -> pd.Series:
    normal_range = X_benign[cols].quantile(0.99) - X_benign[cols].quantile(0.01)
    return budget * normal_range


# Recalculate rates and averages, so they still match the totals after the attacker changes those
def recompute_derived(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    seconds = X[C.FLOW_DURATION_COL] / 1e6   # the duration is in microseconds
    packets = X[C.FWD_PKTS_COL]
    all_bytes = X[C.FWD_BYTES_COL] + X[C.BWD_BYTES_COL]
    all_packets = packets + X[C.BWD_PKTS_COL]

    # where() keeps the old value when we would be dividing by 0
    X[C.FLOW_BYTES_S_COL] = (all_bytes / seconds).where(seconds > 0, X[C.FLOW_BYTES_S_COL])
    X[C.FLOW_PKTS_S_COL] = (all_packets / seconds).where(seconds > 0, X[C.FLOW_PKTS_S_COL])
    X[C.FWD_PKTS_S_COL] = (packets / seconds).where(seconds > 0, X[C.FWD_PKTS_S_COL])
    X[C.FWD_PKT_LEN_MEAN_COL] = (X[C.FWD_BYTES_COL] / packets).where(packets > 0, X[C.FWD_PKT_LEN_MEAN_COL])
    return X


# Disguise attack flows with random increases, keeping a change only if it lowers the attack score.
# "Black-box" means it only sees the model's scores, never how the model works inside.
# Returns the disguised flows, and True/False for whether each one got past the detector.
def evade(
    model,
    X_attack: pd.DataFrame,
    threshold: float,
    budgets: pd.Series,
    n_tries: int = 50,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    cols = list(budgets.index)
    changing = cols + C.DERIVED_COLS

    # Whole-number columns can't hold decimals, so turn the ones we change into float
    original = X_attack.astype({col: "float64" for col in changing})
    best = original.copy()
    best_score = score(model, best)

    for _ in range(n_tries):
        # Row positions of the flows that are still being caught
        active = np.flatnonzero(best_score > threshold)
        if len(active) == 0:
            break

        # A random step from 0 up to the full budget, for every flow and feature.
        # Always start from the original flow, so steps never add up to more than the budget.
        step = rng.uniform(0, 1, size=(len(active), len(cols))) * budgets.to_numpy()
        candidate = original.iloc[active].copy()
        candidate[cols] += step
        candidate[C.FWD_PKTS_COL] = np.floor(candidate[C.FWD_PKTS_COL])   # no half packets
        candidate = recompute_derived(candidate)

        # Keep only the candidates that look less like an attack than the best so far
        candidate_score = score(model, candidate)
        better = candidate_score < best_score[active]
        improved = active[better]
        best.iloc[improved, best.columns.get_indexer(changing)] = candidate.loc[better, changing].to_numpy()
        best_score[improved] = candidate_score[better]

    return best, best_score <= threshold