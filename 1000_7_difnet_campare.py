import sys
import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import IterableDataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================
H5_PATH = r"train_all_n1000_d7.h5"

EFFICIENT_KAN_PATH = r"J:\program\kan\efficient-kan-master\src\efficient_kan"
GAUSS_KAN_PATH     = r"J:\program\kan\efficient-kan-master\examples\KAN_LDLC"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32
SEED = 42

DEPTH = 2
HIDDEN = 14
OUT_DIM = 2
GRID_SIZE = 5

EPOCHS = 25
BATCH_SIZE = 512
LR = 1e-3
WD = 1e-4
GAMMA = 0.85

CHUNK_ROWS = 262144
STEPS_PER_EPOCH = 2000
VAL_STEPS = 400

USE_STANDARDIZE = True
STAT_MAX_ROWS = 2_000_000

SPLIT_MOD = 5
SPLIT_SEED = 123

EPS_V = 1e-9
LOG_TARGET2 = False

# Fair comparison: keep both False first.
# EfficientKAN's update_grid is numerically fragile on your data.
EFFICIENT_USE_UPDATE_GRID = False
GAUSS_USE_UPDATE_GRID = False
GRID_WARMUP_EPOCHS = 5

# 20-dim INFO-domain input
FEATURE_KEYS = [
    "x_m_div_v",     # (N, d-1)
    "x_inv_v",       # (N, d-1)
#    "H_reshpin",     # (N, d-1)
    "y_div_sigma2",  # (N, 1)
    "inv_sigma2",    # (N, 1)
]

TARGET_KEYS = [
    "y_out_m",         # (N, 1)
    "leg_y_v_out_raw", # (N, 1)
]

# ============================================================
# IMPORT BOTH KANs
# ============================================================
if EFFICIENT_KAN_PATH not in sys.path:
    sys.path.append(EFFICIENT_KAN_PATH)
from kan import KAN as EfficientKAN

if GAUSS_KAN_PATH not in sys.path:
    sys.path.append(GAUSS_KAN_PATH)
from Gauss_KAN import KAN as GaussKAN

# ============================================================
# HELPERS
# ============================================================
_WARNED_UPDATE_GRID_FAILURE = set()

def check_keys_exist(h5_path: str, keys):
    with h5py.File(h5_path, "r") as f:
        missing = [k for k in keys if k not in f]
        if missing:
            print("[H5] Available keys:", list(f.keys())[:50], " ...")
            raise KeyError(f"Missing keys in H5: {missing}")

def infer_dim_from_h5(h5_path: str, keys):
    with h5py.File(h5_path, "r") as f:
        dims = []
        for k in keys:
            shp = f[k].shape
            if len(shp) != 2:
                raise ValueError(f"Expect 2D dataset for {k}, got shape={shp}")
            dims.append(shp[1])
        return int(sum(dims))

def _val_mask_for_indices(idx_u32: np.ndarray, mod: int, seed: int) -> np.ndarray:
    x = idx_u32 ^ (idx_u32 >> np.uint32(16))
    x = (x * np.uint32(0x45D9F3B)) & np.uint32(0xFFFFFFFF)
    x = x ^ (x >> np.uint32(16))
    x = (x + np.uint32(seed)) % np.uint32(mod)
    return (x == 0)

def count_params(model: nn.Module):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def safe_model_forward(model, xb, model_type: str, use_update_grid: bool):
    """
    Safely call model forward.
    - EfficientKAN: grid update disabled by default because lstsq can fail.
    - GaussKAN: optional update_grid, guarded by try/except.
    """
    if model_type == "efficient_kan":
        allow_update_grid = EFFICIENT_USE_UPDATE_GRID and use_update_grid
    elif model_type == "gauss_kan":
        allow_update_grid = GAUSS_USE_UPDATE_GRID and use_update_grid
    else:
        allow_update_grid = False

    # Try requested mode first
    try:
        return model(xb, update_grid=allow_update_grid)
    except TypeError:
        # Model forward does not accept update_grid
        return model(xb)
    except Exception as e:
        key = (model_type, type(e).__name__)
        if key not in _WARNED_UPDATE_GRID_FAILURE:
            print(f"[WARN] {model_type} update_grid failed: {type(e).__name__}: {e}")
            _WARNED_UPDATE_GRID_FAILURE.add(key)
        # Fallback to plain forward without update_grid
        try:
            return model(xb, update_grid=False)
        except TypeError:
            return model(xb)

# ============================================================
# STREAMING TRAIN-SPLIT MEAN / STD
# ============================================================
def compute_train_mean_std(h5_path: str, max_rows: int = 2_000_000):
    check_keys_exist(h5_path, FEATURE_KEYS)
    feat_dim = infer_dim_from_h5(h5_path, FEATURE_KEYS)

    with h5py.File(h5_path, "r") as f:
        N = f[FEATURE_KEYS[0]].shape[0]

        total_seen = 0
        sum_x = np.zeros((feat_dim,), dtype=np.float64)
        sum_x2 = np.zeros((feat_dim,), dtype=np.float64)

        pbar = tqdm(total=min(N, max_rows), desc="[STAT] estimating mean/std", leave=True)

        for start in range(0, N, CHUNK_ROWS):
            if total_seen >= max_rows:
                break

            end = min(N, start + CHUNK_ROWS)

            idx = np.arange(start, end, dtype=np.uint32)
            val_mask = _val_mask_for_indices(idx, SPLIT_MOD, SPLIT_SEED)
            train_mask = ~val_mask

            X = np.hstack([f[k][start:end] for k in FEATURE_KEYS]).astype(np.float32)
            X_tr = X[train_mask]
            if X_tr.shape[0] == 0:
                continue

            take = min(X_tr.shape[0], max_rows - total_seen)
            X_tr = X_tr[:take]
            X64 = X_tr.astype(np.float64)

            sum_x += X64.sum(axis=0)
            sum_x2 += (X64 ** 2).sum(axis=0)
            total_seen += take
            pbar.update(take)

        pbar.close()

        mean = sum_x / max(total_seen, 1)
        var = sum_x2 / max(total_seen, 1) - mean ** 2
        var = np.maximum(var, 1e-8)
        std = np.sqrt(var)

        return mean.astype(np.float32), std.astype(np.float32)

# ============================================================
# DATASET
# ============================================================
class H5InfoBatchedDataset(IterableDataset):
    def __init__(self, h5_path: str, split: str, batch_size: int,
                 mean: np.ndarray = None, std: np.ndarray = None):
        super().__init__()
        assert split in ["train", "val"]
        self.h5_path = h5_path
        self.split = split
        self.batch_size = batch_size
        self.mean = mean
        self.std = std

    def __iter__(self):
        with h5py.File(self.h5_path, "r") as f:
            N = f[FEATURE_KEYS[0]].shape[0]

            for start in range(0, N, CHUNK_ROWS):
                end = min(N, start + CHUNK_ROWS)

                idx = np.arange(start, end, dtype=np.uint32)
                val_mask = _val_mask_for_indices(idx, SPLIT_MOD, SPLIT_SEED)
                mask = val_mask if self.split == "val" else ~val_mask

                X = np.hstack([f[k][start:end] for k in FEATURE_KEYS]).astype(np.float32)
                Y = np.hstack([f[k][start:end] for k in TARGET_KEYS]).astype(np.float32)

                if LOG_TARGET2:
                    Y[:, 1] = np.log(np.maximum(Y[:, 1], EPS_V))

                X = X[mask]
                Y = Y[mask]
                if X.shape[0] == 0:
                    continue

                if self.mean is not None and self.std is not None:
                    X = (X - self.mean[None, :]) / self.std[None, :]

                M = X.shape[0]
                for s in range(0, M, self.batch_size):
                    e = min(M, s + self.batch_size)
                    xb = torch.from_numpy(X[s:e]).to(dtype=DTYPE)
                    yb = torch.from_numpy(Y[s:e]).to(dtype=DTYPE)
                    yield xb, yb

# ============================================================
# BUILD MODELS
# ============================================================
def build_model(model_type: str, in_dim: int, hidden: int, depth: int):
    widths = [in_dim] + [hidden] * depth + [OUT_DIM]

    if model_type == "efficient_kan":
        # Minimal args for compatibility with the original implementation
        return EfficientKAN(
            widths,
            grid_size=GRID_SIZE,
        )

    elif model_type == "gauss_kan":
        return GaussKAN(
            layers_hidden=widths,
            grid_size=GRID_SIZE,
            scale_noise=0.2,
            scale_base=1.0,
            scale_spline=1.0,
            base_activation=nn.PReLU,
            grid_eps=0.02,
            grid_range=[-1, 1],
            sigma_scale=1.0,
            learnable_sigma=True,
            per_feature_sigma=True,
            normalize_basis=True,
            basis_eps=1e-8,
            enable_standalone_scale_spline=True,
            use_bias=True,
        )

    else:
        raise ValueError("model_type must be 'efficient_kan' or 'gauss_kan'")

# ============================================================
# EVAL
# ============================================================
@torch.no_grad()
def eval_steps(model, loader, loss_fn, model_type: str, max_steps=None):
    model.eval()
    total = 0.0
    steps = 0

    for xb, yb in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        pred = safe_model_forward(
            model=model,
            xb=xb,
            model_type=model_type,
            use_update_grid=False,
        )
        loss = loss_fn(pred, yb).item()

        total += loss
        steps += 1

        if max_steps is not None and steps >= max_steps:
            break

    return total / max(steps, 1)

# ============================================================
# TRAIN
# ============================================================
def train_model(model_type: str, mean: np.ndarray, std: np.ndarray):
    in_dim = infer_dim_from_h5(H5_PATH, FEATURE_KEYS)

    ds_train = H5InfoBatchedDataset(H5_PATH, "train", BATCH_SIZE, mean, std)
    ds_val   = H5InfoBatchedDataset(H5_PATH, "val",   BATCH_SIZE, mean, std)

    dl_train = DataLoader(ds_train, batch_size=None, num_workers=0)
    dl_val   = DataLoader(ds_val,   batch_size=None, num_workers=0)

    model = build_model(model_type, in_dim, HIDDEN, DEPTH).to(DEVICE)
    print(f"\n[{model_type.upper()}] in_dim={in_dim}, depth={DEPTH}, hidden={HIDDEN}, params={count_params(model)}")

    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = optim.lr_scheduler.ExponentialLR(opt, gamma=GAMMA)
    loss_fn = nn.MSELoss()

    best = float("inf")
    best_state = None
    curve = []

    for ep in range(1, EPOCHS + 1):
        model.train()
        pbar = tqdm(dl_train, desc=f"[{model_type}] Ep {ep}/{EPOCHS}", leave=False)

        steps = 0
        for xb, yb in pbar:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            use_update_grid = (ep <= GRID_WARMUP_EPOCHS)

            pred = safe_model_forward(
                model=model,
                xb=xb,
                model_type=model_type,
                use_update_grid=use_update_grid,
            )
            loss = loss_fn(pred, yb)

            opt.zero_grad()
            loss.backward()
            opt.step()

            steps += 1
            pbar.set_postfix(loss=float(loss.item()))

            if STEPS_PER_EPOCH is not None and steps >= STEPS_PER_EPOCH:
                break

        vloss = eval_steps(model, dl_val, loss_fn, model_type=model_type, max_steps=VAL_STEPS)
        curve.append(vloss)
        sch.step()

        if vloss < best:
            best = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"[{model_type}] epoch {ep:02d} val_mse={vloss:.6e}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, curve, best, in_dim

# ============================================================
# MAIN
# ============================================================
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    check_keys_exist(H5_PATH, FEATURE_KEYS + TARGET_KEYS)

    mean = std = None
    if USE_STANDARDIZE:
        mean, std = compute_train_mean_std(H5_PATH, max_rows=STAT_MAX_ROWS)
        print("[STAT] mean/std ready. feat_dim =", mean.shape[0])

    model_eff, curve_eff, best_eff, in_dim = train_model("efficient_kan", mean, std)
    model_gau, curve_gau, best_gau, _      = train_model("gauss_kan", mean, std)

    print("\n===== Summary (INFO domain from H5) =====")
    print(f"EfficientKAN best val mse = {best_eff:.6e}")
    print(f"GaussKAN     best val mse = {best_gau:.6e}")

    plt.figure(figsize=(10, 4))
    plt.plot(curve_eff, label=f"EfficientKAN (best={best_eff:.2e})")
    plt.plot(curve_gau, label=f"GaussKAN (best={best_gau:.2e})")
    plt.xlabel("epoch")
    plt.ylabel("val MSE (log scale)")
    plt.yscale("log")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    torch.save(
        {
            "state_dict": model_eff.state_dict(),
            "mean": mean,
            "std": std,
            "in_dim": in_dim,
            "depth": DEPTH,
            "hidden": HIDDEN,
            "grid_size": GRID_SIZE,
            "model_type": "efficient_kan",
            "feature_keys": FEATURE_KEYS,
            "target_keys": TARGET_KEYS,
            "log_target2": LOG_TARGET2,
            "use_update_grid": EFFICIENT_USE_UPDATE_GRID,
        },
        "best_info_efficient_kan_from_h5.pt",
    )

    torch.save(
        {
            "state_dict": model_gau.state_dict(),
            "mean": mean,
            "std": std,
            "in_dim": in_dim,
            "depth": DEPTH,
            "hidden": HIDDEN,
            "grid_size": GRID_SIZE,
            "model_type": "gauss_kan",
            "feature_keys": FEATURE_KEYS,
            "target_keys": TARGET_KEYS,
            "log_target2": LOG_TARGET2,
            "use_update_grid": GAUSS_USE_UPDATE_GRID,
        },
        "best_info_gauss_kan_from_h5.pt",
    )

    print("Saved: best_info_efficient_kan_from_h5.pt, best_info_gauss_kan_from_h5.pt")


if __name__ == "__main__":
    main()