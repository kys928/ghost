# inspect_xi_usage.py
import os
import torch
import numpy as np

MODEL_DIR = r"C:\Users\adm\Desktop\SecondIndividual\trained_models\mlp_B"
CKPT_PATH = os.path.join(MODEL_DIR, "mlp_B_EH_energy.pt")

ckpt = torch.load(CKPT_PATH, map_location="cpu")
sd = ckpt["state_dict"]
cfg = ckpt["config"]

use_xi = cfg["use_latent_xi"]
xi_dim = cfg["xi_dim"]

print("use_latent_xi:", use_xi, "| xi_dim:", xi_dim)

# y_head.weight shape: (1, hidden+xi_dim)
W = sd["y_head.weight"].numpy().reshape(-1)

if use_xi:
    W_h = W[:-xi_dim]      # weights for backbone features
    W_xi = W[-xi_dim:]     # weights for Xi
    print("||W_h||  =", np.linalg.norm(W_h))
    print("||W_xi|| =", np.linalg.norm(W_xi))
    print("ratio ||W_xi|| / ||W_h|| =", np.linalg.norm(W_xi) / (np.linalg.norm(W_h) + 1e-12))
    print("W_xi values:", W_xi)
else:
    print("No Xi head in this checkpoint.")