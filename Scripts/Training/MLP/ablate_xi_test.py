# ablate_xi_test.py
# Compare TEST performance with Xi enabled vs forcing Xi=0 at the final step.

import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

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

def metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"mse": float(mse), "rmse": rmse, "mae": float(mae), "r2": float(r2)}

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
            return y, xi, h
        return self.y_head(h), None, h

# Load artifacts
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

# Load test
test = maybe_drop_flags(pd.read_csv(TEST_CSV))
X_df = test[cfg["numeric_features"] + cfg["categorical_features"]]
y_true = test[TARGET].to_numpy(float).reshape(-1, 1)

X = preprocess.transform(X_df)
if hasattr(X, "toarray"):
    X = X.toarray()
X_t = torch.tensor(X, dtype=torch.float32).to(DEVICE)

with torch.no_grad():
    yhat_s, xi, h = model(X_t)

# Xi-enabled prediction (scaled -> original)
yhat_s_np = yhat_s.cpu().numpy()
y_pred = y_scaler.inverse_transform(yhat_s_np).reshape(-1)

# Xi-forced-zero prediction (keep h fixed, replace xi with 0 before y_head)
if xi is not None:
    xi0 = torch.zeros_like(xi)
    with torch.no_grad():
        y0_s = model.y_head(torch.cat([h, xi0], dim=1))
    y0_s_np = y0_s.cpu().numpy()
    y_pred_xi0 = y_scaler.inverse_transform(y0_s_np).reshape(-1)
else:
    y_pred_xi0 = y_pred.copy()

y_true_flat = y_true.reshape(-1)

m_with = metrics(y_true_flat, y_pred)
m_xi0  = metrics(y_true_flat, y_pred_xi0)

delta = y_pred - y_pred_xi0

print("\n=== TEST metrics (with Xi) ===")
for k,v in m_with.items():
    print(f"{k}: {v}")

print("\n=== TEST metrics (Xi forced to 0) ===")
for k,v in m_xi0.items():
    print(f"{k}: {v}")

print("\n=== Xi impact on predictions (original units) ===")
print("mean(delta_pred):", float(np.mean(delta)))
print("mean(|delta_pred|):", float(np.mean(np.abs(delta))))
print("max(|delta_pred|):", float(np.max(np.abs(delta))))