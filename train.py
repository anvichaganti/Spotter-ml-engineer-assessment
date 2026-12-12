
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

os.makedirs("outputs", exist_ok=True)

# 1. Load datasets
train = pd.read_csv("data/train-test.csv")
validation = pd.read_csv("data/validation.csv")
template = pd.read_csv("data/validation-predictions-template.csv")
december = pd.read_csv("data/december-chart-inputs.csv")

# 2. Feature engineering
def prepare_data(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["weekday"] = df["date"].dt.dayofweek

    return df[
        ["pickup", "delivery", "distance",
         "equipment", "weight",
         "month", "day", "weekday"]
    ]

X = prepare_data(train)
y = train["posted_rate"]

# 3. Chronological split
dates = pd.to_datetime(train["date"])

train_mask = dates < "2025-09-01"

X_train = X[train_mask]
X_val = X[~train_mask]

y_train = y[train_mask]
y_val = y[~train_mask]

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))

# 4. Preprocessing
numeric = ["distance", "weight", "month", "day", "weekday"]
categorical = ["pickup", "delivery", "equipment"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

# 5. Model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", ExtraTreesRegressor(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# 6. Train
model.fit(X_train, y_train)

# 7. Evaluate
val_predictions = model.predict(X_val)

mae = mean_absolute_error(y_val, val_predictions)
rmse = np.sqrt(mean_squared_error(y_val, val_predictions))

print("\nModel Evaluation")
print("MAE:", mae)
print("RMSE:", rmse)

# Analyse prediction errors
errors = pd.DataFrame({
    "Actual": y_val,
    "Predicted": val_predictions
}, index=y_val.index)

errors["Absolute_Error"] = abs(
    errors["Actual"] - errors["Predicted"]
)

print("\nWorst 10 predictions:")
print(
    errors.sort_values(
        "Absolute_Error",
        ascending=False
    ).head(10)
)

print("\nError statistics:")
print(errors["Absolute_Error"].describe())


# Investigate the worst 10 records
worst = errors.nlargest(10, "Absolute_Error")

details = train.loc[
    worst.index,
    [
        "load_id",
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "market_index",
        "quote_signal",
        "posted_rate"
    ]
].copy()

details["predicted_rate"] = pd.Series(
    val_predictions,
    index=y_val.index
).loc[worst.index]

details["absolute_error"] = worst["Absolute_Error"]

print("\nDetailed analysis of worst 10 records:")
print(details.to_string(index=False))

# 8. Train final model on all development data
model.fit(X, y)

joblib.dump(model, "outputs/model.pkl")

# 9. Validation predictions
X_validation = prepare_data(validation)

predictions = model.predict(X_validation)
predictions = np.maximum(predictions, 0.01)

prediction_map = dict(zip(validation["load_id"], predictions))

template["predicted_rate"] = template["load_id"].map(prediction_map)

template.to_csv(
    "outputs/validation_predictions.csv",
    index=False
)

# 10. December predictions
X_december = prepare_data(december)

december["predicted_rate"] = np.maximum(
    model.predict(X_december), 0.01
)

december.to_csv(
    "outputs/december_predictions.csv",
    index=False
)

print("\nBoth prediction files generated!")
print("Validation:", template.shape)
print("December:", december.shape)
