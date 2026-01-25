# train_mlp_B.py
# MLP regression on the FULL dataset (Option B), with a latent auxiliary Xi head (Option 1).
# - No run_id/pol filtering.
# - pol is included as categorical feature (OneHot). run_id is NOT used (split-by-run).
# - Early stopping on validation loss.
# - LR scheduler reduces LR when val stalls (prints when LR changes).
# - tqdm progress bars for train/val.
# - Saves: model checkpoint (.pt) + preprocess/y_scaler (.joblib) + predictions + report.

import os
import json
import math
import time
import random
import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = r"C:\Users\adm\Desktop\SecondIndividual\Dataset\Clean"
TRAIN_CSV = os.path.join(DATA_DIR, "fields_train_clean.csv")
VAL_CSV   = os.path.join(DATA_DIR, "fields_val_clean.csv")
TEST_CSV  = os.path.join(DATA_DIR, "fields_test_clean.csv")

TARGET = "EH_energy"

DROP_OUTLIERS_IF_PRESENT = True
DROP_OOB_IF_PRESENT = True

# MLP hyperparameters (Phase-1 friendly)
HIDDEN_SIZES = [128, 128]
ACTIVATION = "tanh"      # smooth for fields; try "gelu" if you want
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 512

# Training control
MAX_EPOCHS = 200         # upper bound; early stopping usually stops earlier
PATIENCE = 15            # stop if val does not improve for this many epochs
MIN_DELTA = 1e-6         # require at least this improvement to “count” as improvement
GRAD_CLIP_NORM = 1.0

# Scheduler: reduce LR when validation stalls
SCHED_FACTOR = 0.5
SCHED_PATIENCE = 5
MIN_LR = 1e-5

# Option 1: latent auxiliary field Xi (unsupervised)
USE_LATENT_XI = True
XI_DIM = 1
LAMBDA_XI_MAG = 1e-3  # keeps Xi from exploding (soft “don’t cheat too hard” rule)

OUT_DIR = os.path.join(DATA_DIR, "trained_models", "mlp_B")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

# DataLoader workers (Windows: keep 0 unless you know multiprocessing is stable)
NUM_WORKERS = 0

# -----------------------------
# Reproducibility
# -----------------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# -----------------------------
# Helpers
# -----------------------------
def maybe_drop_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if DROP_OUTLIERS_IF_PRESENT and "is_energy_outlier" in df.columns:
        df = df[df["is_energy_outlier"] == 0]

    if DROP_OOB_IF_PRESENT and "is_oob" in df.columns:
        df = df[df["is_oob"] == 0]

    return df.reset_index(drop=True)

def pick_numeric_features(df: pd.DataFrame) -> list:
    base = ["x", "y", "z"]
    for c in base:
        if c not in df.columns:
            raise ValueError(f"Missing required feature '{c}' in CSV.")
    optional = [c for c in ["t", "f0"] if c in df.columns]
    return base + optional

def metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(math.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"mse": float(mse), "rmse": rmse, "mae": float(mae), "r2": float(r2)}

def act():
    if ACTIVATION.lower() == "gelu":
        return nn.GELU()
    return nn.Tanh()

# -----------------------------
# Load data
# -----------------------------
train = maybe_drop_flags(pd.read_csv(TRAIN_CSV))
val   = maybe_drop_flags(pd.read_csv(VAL_CSV))
test  = maybe_drop_flags(pd.read_csv(TEST_CSV))

if TARGET not in train.columns:
    raise ValueError(f"TARGET='{TARGET}' not found. Available columns: {list(train.columns)}")

numeric_features = pick_numeric_features(train)

# IMPORTANT (split-by-run): do NOT include run_id as a feature.
categorical_features = [c for c in ["pol"] if c in train.columns]

X_train_df = train[numeric_features + categorical_features]
y_train = train[TARGET].to_numpy(float).reshape(-1, 1)

X_val_df = val[numeric_features + categorical_features]
y_val = val[TARGET].to_numpy(float).reshape(-1, 1)

X_test_df = test[numeric_features + categorical_features]
y_test = test[TARGET].to_numpy(float).reshape(-1, 1)

print("\n=== Setup ===")
print(f"Device: {DEVICE}")
print(f"Train/Val/Test sizes: {len(train)} / {len(val)} / {len(test)}")
print(f"Numeric features: {numeric_features}")
print(f"Categorical features: {categorical_features}")
print(f"Target: {TARGET}")

# -----------------------------
# Preprocess: scale numerics + one-hot categoricals
# -----------------------------
transformers = [("num", StandardScaler(), numeric_features)]
if len(categorical_features) > 0:
    # sparse_output works on newer sklearn; sparse works on older.
    try:
        cat_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        cat_enc = OneHotEncoder(handle_unknown="ignore", sparse=False)
    transformers.append(("cat", cat_enc, categorical_features))

preprocess = ColumnTransformer(transformers=transformers, remainder="drop")

X_train = preprocess.fit_transform(X_train_df)
X_val   = preprocess.transform(X_val_df)
X_test  = preprocess.transform(X_test_df)

# In case sklearn returns sparse
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()
    X_val   = X_val.toarray()
    X_test  = X_test.toarray()

print(f"Input dimension after preprocessing: {X_train.shape[1]}")

# Scale target too (training stability)
y_scaler = StandardScaler()
y_train_s = y_scaler.fit_transform(y_train)
y_val_s   = y_scaler.transform(y_val)
y_test_s  = y_scaler.transform(y_test)

# -----------------------------
# Dataset
# -----------------------------
class NumpyDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

pin = (DEVICE == "cuda")
train_loader = DataLoader(
    NumpyDataset(X_train, y_train_s),
    batch_size=BATCH_SIZE, shuffle=True,
    pin_memory=pin, num_workers=NUM_WORKERS
)
val_loader = DataLoader(
    NumpyDataset(X_val, y_val_s),
    batch_size=BATCH_SIZE, shuffle=False,
    pin_memory=pin, num_workers=NUM_WORKERS
)
test_loader = DataLoader(
    NumpyDataset(X_test, y_test_s),
    batch_size=BATCH_SIZE, shuffle=False,
    pin_memory=pin, num_workers=NUM_WORKERS
)

# -----------------------------
# Model
# -----------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_sizes, use_latent_xi: bool, xi_dim: int):
        super().__init__()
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
            self.y_head  = nn.Linear(prev, 1)

    def forward(self, x):
        h = self.backbone(x)
        if self.use_latent_xi:
            xi = self.xi_head(h)
            y  = self.y_head(torch.cat([h, xi], dim=1))
            return y, xi
        return self.y_head(h), None

model = MLP(
    in_dim=X_train.shape[1],
    hidden_sizes=HIDDEN_SIZES,
    use_latent_xi=USE_LATENT_XI,
    xi_dim=XI_DIM
).to(DEVICE)

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
loss_fn = nn.MSELoss()

# Scheduler (no verbose arg; we print LR changes ourselves)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    opt, mode="min", factor=SCHED_FACTOR, patience=SCHED_PATIENCE, min_lr=MIN_LR
)

print("\n=== Training config ===")
print(f"Hidden sizes: {HIDDEN_SIZES} | Activation: {ACTIVATION}")
print(f"LR: {LR} | Weight decay: {WEIGHT_DECAY} | Batch: {BATCH_SIZE}")
print(f"Max epochs: {MAX_EPOCHS} | Early-stop patience: {PATIENCE}")
print(f"Latent Xi: {USE_LATENT_XI} | Xi dim: {XI_DIM} | lambda_xi_mag: {LAMBDA_XI_MAG}")

# -----------------------------
# Train (early stopping)
# -----------------------------
best_val = float("inf")
best_state = None
pat = 0

for epoch in range(1, MAX_EPOCHS + 1):
    t0 = time.perf_counter()

    # ---- train ----
    model.train()
    train_losses = []
    running = 0.0
    n_seen = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{MAX_EPOCHS} [train]", leave=False)
    for xb, yb in pbar:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        opt.zero_grad(set_to_none=True)
        yhat, xi = model(xb)
        loss = loss_fn(yhat, yb)

        if USE_LATENT_XI and xi is not None:
            loss = loss + LAMBDA_XI_MAG * (xi.pow(2).mean())

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
        opt.step()

        loss_item = float(loss.item())
        train_losses.append(loss_item)

        # running avg for tqdm
        bs = xb.shape[0]
        running += loss_item * bs
        n_seen += bs
        pbar.set_postfix(loss=f"{(running/max(n_seen,1)):.4f}")

    # ---- validate ----
    model.eval()
    val_losses = []
    v_running = 0.0
    v_seen = 0

    vbar = tqdm(val_loader, desc=f"Epoch {epoch:03d}/{MAX_EPOCHS} [val]  ", leave=False)
    with torch.no_grad():
        for xb, yb in vbar:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            yhat, xi = model(xb)
            loss = loss_fn(yhat, yb)

            if USE_LATENT_XI and xi is not None:
                loss = loss + LAMBDA_XI_MAG * (xi.pow(2).mean())

            loss_item = float(loss.item())
            val_losses.append(loss_item)

            bs = xb.shape[0]
            v_running += loss_item * bs
            v_seen += bs
            vbar.set_postfix(val_loss=f"{(v_running/max(v_seen,1)):.4f}")

    tr = float(np.mean(train_losses))
    va = float(np.mean(val_losses))

    # scheduler + print LR changes
    prev_lr = opt.param_groups[0]["lr"]
    scheduler.step(va)
    new_lr = opt.param_groups[0]["lr"]
    lr_note = ""
    if new_lr < prev_lr:
        lr_note = f" | LR reduced: {prev_lr:.2e} -> {new_lr:.2e}"

    dt = time.perf_counter() - t0
    print(f"Epoch {epoch:03d} | train_loss={tr:.6f} | val_loss={va:.6f} | lr={new_lr:.2e} | time={dt:.2f}s{lr_note}")

    # early stopping
    if va < best_val - MIN_DELTA:
        best_val = va
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        pat = 0
        print(f"  New best val_loss: {best_val:.6f} (saved checkpoint)")
    else:
        pat += 1
        print(f"  No improvement. patience={pat}/{PATIENCE}")
        if pat >= PATIENCE:
            print("Early stopping triggered.")
            break

# Restore best
if best_state is not None:
    model.load_state_dict(best_state)
    print(f"\nRestored best model (best val_loss scaled = {best_val:.6f})")

# -----------------------------
# Evaluate on TEST (original units)
# -----------------------------
model.eval()
pred_s_list = []
true_s_list = []

tbar = tqdm(test_loader, desc="Testing", leave=False)
with torch.no_grad():
    for xb, yb in tbar:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        yhat, _ = model(xb)
        pred_s_list.append(yhat.cpu().numpy())
        true_s_list.append(yb.cpu().numpy())

pred_s = np.vstack(pred_s_list)
true_s = np.vstack(true_s_list)

pred = y_scaler.inverse_transform(pred_s).reshape(-1)
true = y_scaler.inverse_transform(true_s).reshape(-1)

test_metrics = metrics(true, pred)

print("\n=== TEST metrics ===")
for k, v in test_metrics.items():
    print(f"{k}: {v}")

# -----------------------------
# Save artifacts
# -----------------------------
model_path = os.path.join(OUT_DIR, f"mlp_B_{TARGET}.pt")
torch.save({
    "state_dict": model.state_dict(),
    "in_dim": int(X_train.shape[1]),
    "config": {
        "mode": "B (full dataset, shared MLP across pol; run_id excluded)",
        "target": TARGET,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "hidden_sizes": HIDDEN_SIZES,
        "activation": ACTIVATION,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "use_latent_xi": USE_LATENT_XI,
        "xi_dim": XI_DIM,
        "lambda_xi_mag": LAMBDA_XI_MAG
    }
}, model_path)

preprocess_path = os.path.join(OUT_DIR, "preprocess.joblib")
yscaler_path = os.path.join(OUT_DIR, "y_scaler.joblib")
joblib.dump(preprocess, preprocess_path)
joblib.dump(y_scaler, yscaler_path)

pred_df = test.copy()
pred_df["y_true"] = true
pred_df["y_pred"] = pred
pred_df["residual"] = pred_df["y_true"] - pred_df["y_pred"]
pred_df["residual_abs"] = np.abs(pred_df["residual"])
pred_path = os.path.join(OUT_DIR, f"predictions_test_{TARGET}.csv")
pred_df.to_csv(pred_path, index=False)

report = {
    "mode": "B (full dataset, shared MLP across pol; run_id excluded)",
    "target": TARGET,
    "best_val_loss_scaled": float(best_val),
    "test_metrics": test_metrics,
    "model_path": model_path,
    "preprocess_path": preprocess_path,
    "y_scaler_path": yscaler_path,
    "predictions_path": pred_path
}
report_path = os.path.join(OUT_DIR, f"report_{TARGET}.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\nSaved:")
print(model_path)
print(preprocess_path)
print(yscaler_path)
print(pred_path)
print(report_path)
