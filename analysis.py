from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Pakistan_Used_Cars.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

CURRENT_YEAR = 2026
RANDOM_STATE = 42


def normalise_name(value: str) -> str:
    value = re.sub(r"\bfor sale\b", "", str(value), flags=re.I)
    value = re.sub(r"\b(19|20)\d{2}\b", "", value)
    return re.sub(r"\s+", " ", value).strip()


def model_family(value: str) -> str:
    tokens = normalise_name(value).split()
    if not tokens:
        return "Unknown"
    # Preserve common two-word manufacturers before taking the model token.
    if len(tokens) >= 3 and " ".join(tokens[:2]) in {"Land Rover", "Alfa Romeo"}:
        return " ".join(tokens[:3])
    return " ".join(tokens[:2]) if len(tokens) >= 2 else tokens[0]


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    audit = {"source_rows": int(len(raw))}
    df = raw.drop(columns=["Unnamed: 0"], errors="ignore").copy()
    audit["missing_price_rows"] = int(df["Price (PKR)"].isna().sum())
    df = df.dropna(subset=["Price (PKR)"])
    audit["exact_duplicates_removed"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    valid = (
        df["Model Year"].between(1980, CURRENT_YEAR)
        & df["Mileage"].between(1, 1_000_000)
        & (df["Price (PKR)"] > 0)
        & (df["Engine Capacity"] > 0)
    )
    audit["invalid_rows_removed"] = int((~valid).sum())
    df = df.loc[valid].copy()

    df["brand"] = df["Car Name"].str.split().str[0].fillna("Unknown")
    df["model_family"] = df["Car Name"].map(model_family)
    common_models = set(df["model_family"].value_counts().head(200).index)
    df.loc[~df["model_family"].isin(common_models), "model_family"] = "Other model"
    df["vehicle_age"] = CURRENT_YEAR - df["Model Year"]
    df["log_mileage"] = np.log1p(df["Mileage"])
    df["auction_rating_missing"] = df["Auction Rating"].isna().astype(int)
    audit["analysis_rows"] = int(len(df))
    audit["auction_rating_missing_pct"] = float(df["Auction Rating"].isna().mean() * 100)
    audit["unique_brands"] = int(df["brand"].nunique())
    audit["unique_model_families_before_capping"] = int(
        raw["Car Name"].dropna().map(model_family).nunique()
    )
    return df, audit


def build_model(categorical: list[str], numeric: list[str]) -> Pipeline:
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    )
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    prep = ColumnTransformer(
        [("cat", categorical_pipe, categorical), ("num", numeric_pipe, numeric)],
        verbose_feature_names_out=False,
    )
    cat_mask = [True] * len(categorical) + [False] * len(numeric)
    reg = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.08,
        max_iter=350,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        categorical_features=cat_mask,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("prepare", prep), ("model", reg)])


def main() -> None:
    sns.set_theme(style="whitegrid")
    raw = pd.read_csv(DATA)
    df, audit = clean_data(raw)

    categorical = ["brand", "model_family", "Fuel Type", "Transmission", "Engine Unit"]
    numeric = [
        "vehicle_age",
        "log_mileage",
        "Engine Capacity",
        "Auction Rating",
        "auction_rating_missing",
    ]
    features = categorical + numeric
    target = "Price (PKR)"

    # Price quantiles preserve the broad price mix in a reproducible random holdout.
    price_band = pd.qcut(df[target], q=10, duplicates="drop")
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.20, random_state=RANDOM_STATE, stratify=price_band
    )
    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    model = build_model(categorical, numeric)
    model.fit(train[features], np.log1p(train[target]))
    prediction = np.expm1(model.predict(test[features])).clip(min=0)

    baseline_value = float(train[target].median())
    baseline = np.repeat(baseline_value, len(test))
    mae = mean_absolute_error(test[target], prediction)
    baseline_mae = mean_absolute_error(test[target], baseline)
    rmse = mean_squared_error(test[target], prediction) ** 0.5
    median_ae = median_absolute_error(test[target], prediction)
    r2 = r2_score(test[target], prediction)
    ape = np.abs(prediction - test[target].to_numpy()) / test[target].to_numpy()
    mdape = float(np.median(ape) * 100)
    within_20 = float((ape <= 0.20).mean() * 100)

    results = test[
        ["Car Name", "Model Year", "Mileage", "Fuel Type", "Transmission", target]
    ].copy()
    results["predicted_market_value_pkr"] = prediction.round().astype(int)
    results["value_gap_pkr"] = (
        results["predicted_market_value_pkr"] - results[target]
    ).round().astype(int)
    results["discount_to_estimate_pct"] = (
        results["value_gap_pkr"] / results["predicted_market_value_pkr"].replace(0, np.nan) * 100
    )
    # A 20% buffer is deliberately larger than the test-set median percentage error.
    results["candidate_good_deal"] = results["discount_to_estimate_pct"] >= 20
    results = results.sort_values("discount_to_estimate_pct", ascending=False)
    results.to_csv(OUT / "test_predictions_and_deal_flags.csv", index=False)

    sample_for_importance = test.sample(min(5000, len(test)), random_state=RANDOM_STATE)
    importance = permutation_importance(
        model,
        sample_for_importance[features],
        np.log1p(sample_for_importance[target]),
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {"feature": features, "importance": importance.importances_mean}
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(OUT / "permutation_importance.csv", index=False)

    metrics = {
        **audit,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "baseline_median_pkr": baseline_value,
        "baseline_mae_pkr": float(baseline_mae),
        "model_mae_pkr": float(mae),
        "model_rmse_pkr": float(rmse),
        "model_median_absolute_error_pkr": float(median_ae),
        "model_r2": float(r2),
        "median_absolute_percentage_error": mdape,
        "predictions_within_20_pct": within_20,
        "mae_improvement_pct": float((1 - mae / baseline_mae) * 100),
        "candidate_deals_in_test": int(results["candidate_good_deal"].sum()),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    brand_summary = (
        df.groupby("brand")
        .agg(listings=(target, "size"), median_price_pkr=(target, "median"))
        .sort_values("listings", ascending=False)
        .head(12)
        .reset_index()
    )
    brand_summary.to_csv(OUT / "brand_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    plot_df = brand_summary.sort_values("listings")
    ax.barh(plot_df["brand"], plot_df["listings"], color="#168aad")
    ax.set(title="Listings are concentrated in three manufacturers", xlabel="Cleaned listings", ylabel="")
    fig.tight_layout()
    fig.savefig(FIG / "brand_listing_volume.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    lo = max(1, min(test[target].min(), prediction.min()))
    hi = max(test[target].max(), prediction.max())
    ax.scatter(test[target], prediction, s=12, alpha=0.25, color="#2878b5")
    ax.plot([lo, hi], [lo, hi], "--", color="#f28e2b", label="Perfect prediction")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        title="Held-out asking price versus model estimate",
        xlabel="Observed asking price (PKR, log scale)",
        ylabel="Predicted market value (PKR, log scale)",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "actual_vs_predicted.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    top_imp = importance_df.head(8).sort_values("importance")
    ax.barh(top_imp["feature"], top_imp["importance"], color="#0f9d8a")
    ax.set(title="Permutation importance on held-out listings", xlabel="Increase in log-price MAE after shuffling", ylabel="")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", dpi=220)
    plt.close(fig)

    example_cols = [
        "Car Name",
        target,
        "predicted_market_value_pkr",
        "value_gap_pkr",
        "discount_to_estimate_pct",
    ]
    examples = results.loc[
        results["candidate_good_deal"] & results[target].between(df[target].quantile(.05), df[target].quantile(.95)),
        example_cols,
    ].head(10)
    examples.to_csv(OUT / "illustrative_candidate_deals.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print("\nTop importance:\n", importance_df.head(10).to_string(index=False))
    print("\nIllustrative candidates:\n", examples.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
