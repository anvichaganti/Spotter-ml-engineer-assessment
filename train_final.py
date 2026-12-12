"""
Machine Learning Engineer Assessment
Two-model CatBoost pipeline:
1) Full-feature model for validation.csv
2) Shared-feature model for december-chart-inputs.csv

Expected project structure:
Project/
    Data/
        train-test.csv
        validation.csv
        december-chart-inputs.csv
    Output/
        train.py
        score.py
        readme.md
    outputs/                 (created automatically)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ------------------------------------------------------------
# 1. Paths
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train-test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
DECEMBER_PATH = DATA_DIR / "december-chart-inputs.csv"

for path in [TRAIN_PATH, VALIDATION_PATH, DECEMBER_PATH]:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}\n"
            "Check that the CSV files are inside the project's Data folder."
        )


# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)
december = pd.read_csv(DECEMBER_PATH)

required_train_columns = {
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon", "distance", "equipment",
    "weight", "date", "market_index", "quote_signal", "posted_rate"
}
missing = required_train_columns - set(train.columns)
if missing:
    raise ValueError(f"train-test.csv is missing columns: {sorted(missing)}")

if "load_id" not in validation.columns:
    raise ValueError("validation.csv must contain load_id.")

if "predicted_rate" not in december.columns:
    raise ValueError(
        "december-chart-inputs.csv must contain its predicted_rate column."
    )

train["date"] = pd.to_datetime(train["date"], errors="raise")
validation["date"] = pd.to_datetime(validation["date"], errors="raise")
december["date"] = pd.to_datetime(december["date"], errors="raise")

y = pd.to_numeric(train["posted_rate"], errors="raise")

print("Loaded datasets:")
print(f"Development data: {train.shape}")
print(f"Validation data:  {validation.shape}")
print(f"December data:    {december.shape}")


# ------------------------------------------------------------
# 3. Feature engineering
# ------------------------------------------------------------

CATEGORICAL_FEATURES = ["pickup", "delivery", "equipment", "route"]


def make_features(df, use_full_features):
    """Create features using either all development features or
    only features shared with the December input file."""

    x = df.copy()
    date = pd.to_datetime(x["date"])

    # Calendar features
    x["month"] = date.dt.month
    x["day"] = date.dt.day
    x["weekday"] = date.dt.dayofweek
    x["dayofyear"] = date.dt.dayofyear

    # Route combination
    x["route"] = (
        x["pickup"].fillna("Unknown").astype(str)
        + "__"
        + x["delivery"].fillna("Unknown").astype(str)
    )

    # Treat missing and non-positive weights as missing.
    # Negative shipment weights are not physically meaningful.
    x["weight_clean"] = pd.to_numeric(
        x["weight"], errors="coerce"
    )
    x.loc[x["weight_clean"] <= 0, "weight_clean"] = np.nan

    # Weight relative to distance
    distance = pd.to_numeric(x["distance"], errors="coerce")
    x["weight_per_mile"] = (
        x["weight_clean"] / distance.replace(0, np.nan)
    )

    # CatBoost accepts missing numeric values, but categorical
    # values must be represented as strings.
    for col in CATEGORICAL_FEATURES:
        x[col] = x[col].fillna("Unknown").astype(str)

    shared_columns = [
        "pickup",
        "delivery",
        "equipment",
        "route",
        "distance",
        "weight_clean",
        "month",
        "day",
        "weekday",
        "dayofyear",
        "weight_per_mile",
    ]

    if use_full_features:
        full_columns = [
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "market_index",
            "quote_signal",
        ]
        columns = (
            shared_columns[:4]
            + full_columns
            + shared_columns[4:]
        )
    else:
        columns = shared_columns

    # Convert numeric columns safely.
    for col in columns:
        if col not in CATEGORICAL_FEATURES:
            x[col] = pd.to_numeric(x[col], errors="coerce")

    return x[columns]


# ------------------------------------------------------------
# 4. Chronological holdout
# ------------------------------------------------------------

# Train on January-August and evaluate on September-October.
# This simulates predicting future dates without random splitting.
holdout_start = pd.Timestamp("2025-09-01")
dates = pd.to_datetime(train["date"])

fit_mask = dates < holdout_start
holdout_mask = dates >= holdout_start

if fit_mask.sum() == 0 or holdout_mask.sum() == 0:
    raise ValueError("The chronological split produced an empty partition.")

development_fit = train.loc[fit_mask].copy()
development_holdout = train.loc[holdout_mask].copy()

y_fit = y.loc[fit_mask]
y_holdout = y.loc[holdout_mask]

print("\nChronological evaluation split:")
print(f"Training rows:   {len(development_fit)}")
print(f"Holdout rows:    {len(development_holdout)}")
print(
    f"Training dates:  {development_fit['date'].min().date()} "
    f"to {development_fit['date'].max().date()}"
)
print(
    f"Holdout dates:   {development_holdout['date'].min().date()} "
    f"to {development_holdout['date'].max().date()}"
)


# ------------------------------------------------------------
# 5. Model training and evaluation helper
# ------------------------------------------------------------

def create_model(iterations):
    return CatBoostRegressor(
        iterations=iterations,
        depth=7,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="MAE",
        l2_leaf_reg=5,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )


def evaluate_and_refit(feature_type, model_filename):
    """Evaluate on the chronological holdout, then refit on all
    48,000 labelled rows using the selected iteration count."""

    use_full = feature_type == "full"

    x_fit = make_features(development_fit, use_full)
    x_holdout = make_features(development_holdout, use_full)
    x_all = make_features(train, use_full)

    eval_model = create_model(iterations=500)
    eval_model.fit(
        x_fit,
        y_fit,
        cat_features=CATEGORICAL_FEATURES,
        eval_set=(x_holdout, y_holdout),
        early_stopping_rounds=60,
        verbose=False,
    )

    holdout_predictions = eval_model.predict(x_holdout)
    mae = mean_absolute_error(y_holdout, holdout_predictions)
    rmse = np.sqrt(mean_squared_error(y_holdout, holdout_predictions))

    best_iteration = eval_model.get_best_iteration()
    final_iterations = max(1, best_iteration + 1)

    print(f"\n{feature_type.upper()} FEATURE MODEL")
    print(f"Holdout MAE:  {mae:.4f}")
    print(f"Holdout RMSE: {rmse:.4f}")
    print(f"Selected iterations: {final_iterations}")

    # Refit on all labelled development data for final predictions.
    final_model = create_model(iterations=final_iterations)
    final_model.fit(
        x_all,
        y,
        cat_features=CATEGORICAL_FEATURES,
        verbose=False,
    )

    final_model.save_model(str(OUTPUT_DIR / model_filename))

    return final_model, mae, rmse


# ------------------------------------------------------------
# 6. Train full-feature model for the 12,000 validation rows
# ------------------------------------------------------------

validation_model, validation_mae, validation_rmse = evaluate_and_refit(
    feature_type="full",
    model_filename="validation_full_feature_model.cbm",
)

validation_features = make_features(validation, use_full_features=True)
validation_predictions = validation_model.predict(validation_features)
validation_predictions = np.maximum(validation_predictions, 0.01)

validation_output = pd.DataFrame({
    "load_id": validation["load_id"],
    "predicted_rate": validation_predictions,
})

validation_output.to_csv(
    OUTPUT_DIR / "validation_predictions.csv",
    index=False,
)


# ------------------------------------------------------------
# 7. Train shared-feature model for the 31 December rows
# ------------------------------------------------------------

december_model, december_mae, december_rmse = evaluate_and_refit(
    feature_type="shared",
    model_filename="december_shared_feature_model.cbm",
)

december_features = make_features(december, use_full_features=False)
december_predictions = december_model.predict(december_features)
december_predictions = np.maximum(december_predictions, 0.01)

december_output = december.copy()
december_output["predicted_rate"] = december_predictions

december_output.to_csv(
    OUTPUT_DIR / "december_predictions.csv",
    index=False,
)


# ------------------------------------------------------------
# 8. Final checks
# ------------------------------------------------------------

assert len(validation_output) == 12000, (
    f"Expected 12,000 validation rows, got {len(validation_output)}"
)
assert validation_output["load_id"].is_unique, (
    "Validation load_id values are not unique."
)
assert validation_output["predicted_rate"].notna().all()
assert (validation_output["predicted_rate"] > 0).all()

assert len(december_output) == 31, (
    f"Expected 31 December rows, got {len(december_output)}"
)
assert december_output["predicted_rate"].notna().all()
assert (december_output["predicted_rate"] > 0).all()

expected_dates = pd.date_range("2025-12-01", "2025-12-31", freq="D")
actual_dates = pd.to_datetime(december_output["date"])

assert actual_dates.dt.normalize().sort_values().reset_index(drop=True).equals(
    pd.Series(expected_dates, name="date")
), "December output does not contain exactly December 1-31, 2025."

print("\nSUCCESS: Both prediction files were generated.")
print(f"Validation output: {OUTPUT_DIR / 'validation_predictions.csv'}")
print(f"Validation shape: {validation_output.shape}")
print(f"December output:   {OUTPUT_DIR / 'december_predictions.csv'}")
print(f"December shape:    {december_output.shape}")
print("\nInternal holdout metrics (September-October):")
print(f"Full-feature model MAE:  {validation_mae:.4f}")
print(f"Full-feature model RMSE: {validation_rmse:.4f}")
print(f"Shared-feature model MAE:  {december_mae:.4f}")
print(f"Shared-feature model RMSE: {december_rmse:.4f}")
print("\nNext: run the official score.py command from the project root.")
