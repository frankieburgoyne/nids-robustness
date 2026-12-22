from pathlib import Path

from matplotlib.figure import Figure

from nids.explain import global_importance, top_reasons
from nids.features import add_labels, clean, feature_matrix
from nids.load import read_parquet
from nids.split import split_random
from nids.train import load_artifacts, score

ROOT = Path(__file__).resolve().parents[1]   # the repo folder
DATA_PATH = ROOT / "data" / "cicids2017.parquet"
FIGURE_DIR = ROOT / "reports" / "figures"
SAMPLE_SIZE = 2_000
TOP_N = 15       # bars per chart
SEED = 42

# SHAP measures each model in its own units, so don't compare bar lengths between the two charts
UNITS = {"rf": "attack probability", "xgb": "log-odds of attack"}

# Script to chart which features the saved rf and xgb models rely on most (2017 test data)


def plot_importance(importance, name: str, path: Path) -> None:
    top = importance.head(TOP_N)[::-1]   # barh draws from the bottom up, so flip to put the biggest on top

    fig = Figure(figsize=(8, 5.5))
    ax = fig.subplots()
    ax.barh(top.index, top.values, height=0.7)
    ax.set_xlabel(f"Average push on the score (mean |SHAP|, {UNITS[name]})")
    ax.set_title(f"What {name} relies on most (top {len(top)} features)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main() -> None:
    print("Loading, cleaning and labeling...", flush=True)
    df = add_labels(clean(read_parquet(DATA_PATH)))
    X, y, family = feature_matrix(df)

    # Same split and seed as E1, so these are flows the saved models never trained on
    s = split_random(X, y, family, seed=SEED)
    sample = s.X_test.sample(SAMPLE_SIZE, random_state=SEED)

    for name in ("xgb", "rf"):
        model, threshold, features = load_artifacts(ROOT / "models", name)
        rows = sample[features]   # same columns, same order as in training

        print(f"\nExplaining {name} on {len(rows):,} flows...", flush=True)
        importance = global_importance(model, rows)
        print(importance.head(10).round(4).to_string())
        plot_importance(importance, name, FIGURE_DIR / f"importance_{name}.png")

        # One real example: the first flow in the sample that this model flags
        flagged = rows[score(model, rows) > threshold].head(1)
        if len(flagged) > 0:
            print("Example alert, top reasons:")
            for feature, push in top_reasons(model, flagged)[0]:
                print(f"  {feature}: {push:+.4f}")


if __name__ == "__main__":
    main()