from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


# One labeled container for all nine pieces, so we can write s.X_train instead of remembering an order
@dataclass
class Splits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    fam_train: pd.Series
    fam_val: pd.Series
    fam_test: pd.Series


# Shuffle and split 70% train / 15% validation / 15% test, with the same mix of families in each
def split_random(X, y, family, seed=42):
    # First cut: 70% for training, 30% set aside
    X_train, X_rest, y_train, y_rest, fam_train, fam_rest = train_test_split(
        X, y, family, test_size=0.30, stratify=family, random_state=seed
    )

    # Second cut: half of the 30% for validation, half for test (15% each)
    X_val, X_test, y_val, y_test, fam_val, fam_test = train_test_split(
        X_rest, y_rest, fam_rest, test_size=0.50, stratify=fam_rest, random_state=seed
    )

    return Splits(
        X_train=X_train, X_val=X_val, X_test=X_test,
        y_train=y_train, y_val=y_val, y_test=y_test,
        fam_train=fam_train, fam_val=fam_val, fam_test=fam_test,
    )


# Hide one attack family from training and validation, so it only ever shows up in the test set
def split_leave_family_out(X, y, family, held_out, seed=42):
    # True for every row of the hidden family
    hidden = family == held_out
    if not hidden.any():
        raise ValueError(f"Family {held_out!r} not found. Choices: {sorted(family.unique())}")

    # Split everything else as usual (~ means "not")
    s = split_random(X[~hidden], y[~hidden], family[~hidden], seed=seed)

    # Add every hidden row to the test set only
    s.X_test = pd.concat([s.X_test, X[hidden]])
    s.y_test = pd.concat([s.y_test, y[hidden]])
    s.fam_test = pd.concat([s.fam_test, family[hidden]])
    return s