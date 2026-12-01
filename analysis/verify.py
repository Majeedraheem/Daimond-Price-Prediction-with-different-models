"""Compare diamond price models on a shared holdout."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC = ["carat", "depth", "table", "x", "y", "z"]
QUALITY = ["cut", "color", "clarity"]
CHARTS = Path(__file__).resolve().parents[1] / "charts"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, metadata={"Date": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to the public diamonds CSV")
    raw = pd.read_csv(parser.parse_args().csv)
    # Zero dimensions are physically invalid. Keep only complete model inputs.
    data = raw.dropna(subset=[*NUMERIC, *QUALITY, "price"])
    data = data.loc[data[["carat", "x", "y", "z", "price"]].gt(0).all(axis=1)]
    x, y = data[NUMERIC + QUALITY], data["price"]
    # Keep identical predictor profiles together across repeated records.
    groups = pd.util.hash_pandas_object(x, index=False)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
                       .split(x, y, groups=groups))
    assert not set(groups.iloc[train]) & set(groups.iloc[test])

    def pipeline(model):
        # Fit the category encoder on training rows only. Keep prices in USD.
        transform = ColumnTransformer([
            ("measurements", "passthrough", NUMERIC),
            ("quality", OneHotEncoder(handle_unknown="ignore", sparse_output=False), QUALITY),
        ])
        return make_pipeline(transform, model)

    models = {
        "Training median": DummyRegressor(strategy="median"),
        "Linear regression": pipeline(LinearRegression()),
        "Gradient boosting": pipeline(HistGradientBoostingRegressor(random_state=42)),
    }
    errors = {}
    predictions = {}
    print(f"Raw: {len(raw):,}; eligible: {len(data):,}; holdout: {len(test):,}")
    for name, model in models.items():
        model.fit(x.iloc[train], y.iloc[train])
        pred = model.predict(x.iloc[test])
        predictions[name] = pred
        errors[name] = mean_absolute_error(y.iloc[test], pred)
        print(f"{name}: MAE={errors[name]:.2f}; RMSE={root_mean_squared_error(y.iloc[test], pred):.2f}; "
              f"R²={r2_score(y.iloc[test], pred):.4f}")

    CHARTS.mkdir(exist_ok=True)
    plt.rcParams.update({"svg.hashsalt": "diamond-price", "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    ax.hexbin(data["carat"], y, gridsize=17, mincnt=1, bins="log", cmap="Blues")
    ax.set(title="Price generally rises with carat", xlabel="Carat", ylabel="Price (USD)")
    save(fig, "carat-and-price.svg")

    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    bars = ax.barh(list(errors), list(errors.values()), color="#28647e")
    ax.bar_label(bars, fmt="$%.0f", padding=4)
    ax.set(title="Price error on the same holdout", xlabel="Mean absolute error (USD)",
           xlim=(0, max(errors.values()) * 1.2))
    save(fig, "model-errors.svg")

    best = min(errors, key=errors.get)
    pred = predictions[best]
    actual = y.iloc[test]
    limit = max(actual.max(), pred.max())
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    density = ax.hexbin(actual, pred, gridsize=18, mincnt=1, bins="log", cmap="Blues")
    ax.plot([0, limit], [0, limit], "--", color="#a64e32", label="Exact estimate")
    ax.legend(frameon=False)
    fig.colorbar(density, ax=ax, label="Diamonds per bin")
    ax.set(title=f"{best}: estimated vs. recorded prices",
           xlabel="Recorded price (USD)", ylabel="Estimated price (USD)")
    save(fig, "estimated-vs-recorded.svg")


if __name__ == "__main__":
    main()
