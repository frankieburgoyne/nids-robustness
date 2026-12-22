import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


# One SHAP value per flow and per feature: how much that feature pushed the score.
# Above 0 = pushed toward "attack". Below 0 = pushed toward "benign".
def _attack_shap_values(model, X: pd.DataFrame) -> np.ndarray:
    # Our logistic regression is a Pipeline (scaler + model), and TreeExplainer only reads trees
    if isinstance(model, Pipeline):
        raise NotImplementedError("Explanations only work for the tree models: rf and xgb")

    values = np.asarray(shap.TreeExplainer(model).shap_values(X))

    # xgb gives a table: (flows, features). rf gives one table per class: (flows, features, classes).
    # Class 1 is attack, so keep only that table.
    if values.ndim == 3:
        values = values[:, :, 1]
    return values


# Which features matter most overall? Averages the size of each feature's push over all the flows.
def global_importance(model, X_sample: pd.DataFrame) -> pd.Series:
    values = _attack_shap_values(model, X_sample)

    # abs() drops the minus signs, so pushes in opposite directions don't cancel out
    average_push = np.abs(values).mean(axis=0)
    return pd.Series(average_push, index=X_sample.columns).sort_values(ascending=False)


# Why did each flow get its score? Lists the k features that pushed it hardest toward "attack".
# If fewer than k features pushed toward attack, the last ones listed can be 0 or negative.
def top_reasons(model, X_rows: pd.DataFrame, k: int = 3) -> list[list[tuple[str, float]]]:
    values = _attack_shap_values(model, X_rows)

    reasons = []
    for row in values:
        # argsort gives positions from smallest to largest. [::-1] flips that, [:k] keeps the first k.
        biggest = np.argsort(row)[::-1][:k]
        reasons.append([(X_rows.columns[i], float(row[i])) for i in biggest])
    return reasons