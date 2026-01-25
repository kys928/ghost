# analyze_xi_test.py
# Loads the trained MLP + preprocess + y_scaler, computes y_pred and Xi on TEST,
# saves a CSV with xi and residuals, and prints simple summaries.

import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# -----------------------------
# PATHS (EDIT THESE)
# -----------------------------
DATASET_DIR = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\Clean"
MODEL_DIR   = r"C:\Users\adm\Desktop\SecondIndividual\trained_models\mlp_B"

TEST_CSV = os.path.join(DATASET_DIR, "fields_test_clean.csv")

CKPT_PATH       = os.path.join(MODEL_DIR, "mlp_B_EH_energy.pt")
PREPROCESS_PATH = os.path.join(MODEL_DIR, "preprocess.joblib")
YSCALER_PATH    = os.path.join(MODEL_DIR, "y_scaler.joblib")

TARGET = "EH_energy"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DROP_OUTLIERS_IF_PRESENT = True
DROP_OOB_IF_PRESENT = True


def maybe_drop_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if DROP_OUTLIERS_IF_PRESENT and "is_energy_outlier" in df.columns:
        df = df[df["is_energy_outlier"] == 0]
    if DROP_OOB_IF_PRESENT and "is_oob" in df.columns:
        df = df[df["is_oob"] == 0]
    return df.reset_index(drop=True)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_sizes, activation, use_latent_xi=True, xi_dim=1):
        super().__init__()

        def act():
            return nn.GELU() if activation.lower() == "gelu" else nn.Tanh()

        layers = []
        prev = in_dim
        for h in hidden_sizes:
            layers += [nn.Linear(prev, h), act()]
            prev = h
        self.backbone = nn.Sequential(*layers)

        self.use_latent_xi = use_latent_xi
        self.xi_dim = xi_dim

        if use_latent_xi:
            self.xi_head = nn.Linear(prev, xi_dim)
            self.y_head  = nn.Linear(prev + xi_dim, 1)
        else:
            self.y_head = nn.Linear(prev, 1)

    def forward(self, x):
        h = self.backbone(x)
        if self.use_latent_xi:
            xi = self.xi_head(h)
            y  = self.y_head(torch.cat([h, xi], dim=1))
            return y, xi
        return self.y_head(h), None


# -----------------------------
# Load artifacts
# -----------------------------
if not os.path.exists(CKPT_PATH):
    raise FileNotFoundError(f"Missing checkpoint: {CKPT_PATH}")
if not os.path.exists(PREPROCESS_PATH):
    raise FileNotFoundError(f"Missing preprocess: {PREPROCESS_PATH}")
if not os.path.exists(YSCALER_PATH):
    raise FileNotFoundError(f"Missing y_scaler: {YSCALER_PATH}")

ckpt = torch.load(CKPT_PATH, map_location="cpu")
preprocess = joblib.load(PREPROCESS_PATH)
y_scaler = joblib.load(YSCALER_PATH)

cfg = ckpt["config"]
in_dim = ckpt["in_dim"]

model = MLP(
    in_dim=in_dim,
    hidden_sizes=cfg["hidden_sizes"],
    activation=cfg["activation"],
    use_latent_xi=cfg["use_latent_xi"],
    xi_dim=cfg["xi_dim"],
).to(DEVICE)

model.load_state_dict(ckpt["state_dict"])
model.eval()

# -----------------------------
# Load test & build X exactly like training
# -----------------------------
test = maybe_drop_flags(pd.read_csv(TEST_CSV))

numeric_features = cfg["numeric_features"]
categorical_features = cfg["categorical_features"]

X_df = test[numeric_features + categorical_features]
y_true = test[TARGET].to_numpy(float).reshape(-1, 1)

X = preprocess.transform(X_df)
if hasattr(X, "toarray"):
    X = X.toarray()

X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)

# -----------------------------
# Forward pass
# -----------------------------
with torch.no_grad():
    yhat_s, xi = model(X_t)

yhat_s = yhat_s.cpu().numpy()
xi = xi.cpu().numpy().reshape(-1)

# Back to original units
y_pred = y_scaler.inverse_transform(yhat_s).reshape(-1)
y_true = y_true.reshape(-1)
residual = y_true - y_pred

out = test.copy()
out["y_true"] = y_true
out["y_pred"] = y_pred
out["residual"] = residual
out["residual_abs"] = np.abs(residual)
out["xi"] = xi

out_path = os.path.join(MODEL_DIR, "test_with_xi.csv")
out.to_csv(out_path, index=False)

print("\nSaved:", out_path)

print("\nXi summary:")
print(pd.Series(out["xi"]).describe(percentiles=[0.5, 0.9, 0.99]))

print("\nCorrelation (xi vs residual_abs):")
print(np.corrcoef(out["xi"], out["residual_abs"])[0, 1])

if "pol" in out.columns:
    print("\nXi by pol (mean/std/count):")
    print(out.groupby("pol")["xi"].agg(["mean", "std", "count"]))
