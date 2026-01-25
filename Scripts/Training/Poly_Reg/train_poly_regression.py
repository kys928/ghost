# train_poly_regression.py
# Polynomial (Ridge) regression for field prediction.
# - Uses validation set to pick polynomial degree + ridge strength.
# - Rebuilds the best model once (Fix B: no copying/serialization inside the loop).
# - Saves model + metrics + predictions.

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# -----------------------------
# CONFIG (edit these)
# -----------------------------
DATA_DIR = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\Clean"
TRAIN_CSV = os.path.join(DATA_DIR, "fields_train_clean.csv")
VAL_CSV   = os.path.join(DATA_DIR, "fields_val_clean.csv")
TEST_CSV  = os.path.join(DATA_DIR, "fields_test_clean.csv")

TARGET = "EH_energy"

# Use all runs/pols
FILTER_RUN_ID = None      # None = use all runs
FILTER_POL    = None      # None = use all pols

DROP_OUTLIERS = True      # uses is_energy_outlier flag if present

# Search space (small on purpose, not infinite)
DEGREES = [2, 3, 4, 5]
RIDGE_ALPHAS = [1e-6, 1e-4, 1e-2, 1.0, 10.0, 100.0]

OUT_DIR = os.path.join(DATA_DIR, "trained_models", "poly_ridge")
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Helpers
# -----------------------------
def maybe_filter(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if FILTER_RUN_ID is not None and "run_id" in df.columns:
        df = df[df["run_id"] == FILTER_RUN_ID]

    if FILTER_POL is not None and "pol" in df.columns:
        df = df[df["pol"] == FILTER_POL]

    if DROP_OUTLIERS and "is_energy_outlier" in df.columns:
        df = df[df["is_energy_outlier"] == 0]

    if "is_oob" in df.columns:
        df = df[df["is_oob"] == 0]

    return df.reset_index(drop=True)

def metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"mse": float(mse), "rmse": rmse, "mae": float(mae), "r2": float(r2)}

def build_model(degree: int, ridge_alpha: float,
                numeric_features: list, categorical_features: list) -> Pipeline:
    """
    Builds a fresh Pipeline for a given (degree, alpha).
    This is the 'Fix B' approach: store best knobs, rebuild the model once.
    """
    transformers = [
        ("num", Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=degree, include_bias=False))
        ]), numeric_features)
    ]

    # Only add categorical branch if we actually have categorical features
    if len(categorical_features) > 0:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    model = Pipeline([
        ("prep", preprocessor),
        ("ridge", Ridge(alpha=ridge_alpha))
    ])
    return model

# -----------------------------
# Load data
# -----------------------------
train = maybe_filter(pd.read_csv(TRAIN_CSV))
val   = maybe_filter(pd.read_csv(VAL_CSV))
test  = maybe_filter(pd.read_csv(TEST_CSV))

if TARGET not in train.columns:
    raise ValueError(f"TARGET='{TARGET}' not found. Available columns: {list(train.columns)}")

# Features: numeric + categorical (only include cat columns if not filtered away)
numeric_features = ["x", "y", "z"]
for c in numeric_features:
    if c not in train.columns:
        raise ValueError(f"Missing required numeric feature '{c}' in CSV.")

categorical_features = []
if FILTER_POL is None and "pol" in train.columns:
    categorical_features.append("pol")


X_train = train[numeric_features + categorical_features]
y_train = train[TARGET].to_numpy(float)

X_val = val[numeric_features + categorical_features]
y_val = val[TARGET].to_numpy(float)

X_test = test[numeric_features + categorical_features]
y_test = test[TARGET].to_numpy(float)

# -----------------------------
# Model selection (degree + ridge alpha) using VAL set
# -----------------------------
best_val_mse = np.inf
best_degree = None
best_alpha = None

for deg in DEGREES:
    for a in RIDGE_ALPHAS:
        model = build_model(
            degree=deg,
            ridge_alpha=a,
            numeric_features=numeric_features,
            categorical_features=categorical_features
        )

        model.fit(X_train, y_train)
        pred_val = model.predict(X_val)
        mse_val = mean_squared_error(y_val, pred_val)

        if mse_val < best_val_mse:
            best_val_mse = float(mse_val)
            best_degree = deg
            best_alpha = float(a)

print("\n=== Best polynomial regression (by VAL MSE) ===")
print(f"degree      = {best_degree}")
print(f"ridge alpha = {best_alpha}")
print(f"val MSE     = {best_val_mse:.6g}")

# -----------------------------
# Refit on TRAIN+VAL, then evaluate on TEST
# -----------------------------
trainval = pd.concat([train, val], axis=0).reset_index(drop=True)
X_trainval = trainval[numeric_features + categorical_features]
y_trainval = trainval[TARGET].to_numpy(float)

final_model = build_model(
    degree=best_degree,
    ridge_alpha=best_alpha,
    numeric_features=numeric_features,
    categorical_features=categorical_features
)
final_model.fit(X_trainval, y_trainval)

pred_test = final_model.predict(X_test)
test_metrics = metrics(y_test, pred_test)

print("\n=== TEST metrics ===")
for k, v in test_metrics.items():
    print(f"{k}: {v}")

# -----------------------------
# Save artifacts
# -----------------------------
model_path = os.path.join(
    OUT_DIR,
    f"poly_ridge_{TARGET}_deg{best_degree}_a{best_alpha}.joblib"
)
joblib.dump(final_model, model_path)

pred_df = test.copy()
pred_df["y_true"] = y_test
pred_df["y_pred"] = pred_test
pred_df["residual"] = pred_df["y_true"] - pred_df["y_pred"]
pred_df["residual_abs"] = np.abs(pred_df["residual"])
pred_path = os.path.join(OUT_DIR, f"predictions_test_{TARGET}.csv")
pred_df.to_csv(pred_path, index=False)

report = {
    "target": TARGET,
    "filter_run_id": FILTER_RUN_ID,
    "filter_pol": FILTER_POL,
    "drop_outliers": DROP_OUTLIERS,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "best_degree": best_degree,
    "best_ridge_alpha": best_alpha,
    "val_mse": best_val_mse,
    "test_metrics": test_metrics,
    "model_path": model_path,
    "predictions_path": pred_path
}
report_path = os.path.join(OUT_DIR, f"report_{TARGET}.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\nSaved:")
print(model_path)
print(pred_path)
print(report_path)
