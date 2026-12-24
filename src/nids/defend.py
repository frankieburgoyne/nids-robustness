import pandas as pd

from nids.attack import evade


# Adversarial training: add disguised attacks, labeled as attacks, to the training data.
# The original rows stay first and unchanged. The new rows go at the end.
def adversarial_augment(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    budgets: pd.Series,
    threshold: float,
    n: int = 20_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    attacks = X_train[y_train == 1]
    sample = attacks.sample(min(n, len(attacks)), random_state=seed)

    # Keep every disguised flow, even the ones that didn't get past the model
    X_disguised, _ = evade(model, sample, threshold, budgets, seed=seed)
    y_disguised = pd.Series(1, index=X_disguised.index, name=y_train.name)

    X_new = pd.concat([X_train, X_disguised], ignore_index=True)
    y_new = pd.concat([y_train, y_disguised], ignore_index=True)
    return X_new, y_new