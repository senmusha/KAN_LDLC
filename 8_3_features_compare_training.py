import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

NPZ_PATH = "train_data_both_domains.npz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------
# utils: standardize
# -------------------------
class StandardScalerTorch:
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.mean = None
        self.std = None

    def fit(self, x: torch.Tensor):
        self.mean = x.mean(dim=0, keepdim=True)
        self.std = x.std(dim=0, keepdim=True).clamp_min(self.eps)
        return self

    def transform(self, x: torch.Tensor):
        return (x - self.mean) / self.std

    def inverse_transform(self, x: torch.Tensor):
        return x * self.std + self.mean

    def fit_transform(self, x: torch.Tensor):
        self.fit(x)
        return self.transform(x)


# -------------------------
# dataset builder
# -------------------------
def load_features_targets(npz_path: str, domain: str = "legacy", target_v: str = "raw"):
    """
    domain:
      - "legacy": [m_center_others, v_others, h_others, y, sigma2]
      - "info"  : [m/v, 1/v, h, y/sigma2, 1/sigma2]

    target:
      y = [m_out, log(v_out_*)]
      target_v: "raw" or "clip"
    """
    data = np.load(npz_path)
    eps_v = 1e-9

    if domain == "legacy":
        X = np.hstack([
            data["leg_m_center"],
            data["leg_v"],
            data["leg_h"],
            data["leg_y"],
            data["leg_sigma2"],
        ]).astype(np.float32)

        m_out = data["leg_y_m_out"].astype(np.float32)
        if target_v == "raw":
            v_out = data["leg_y_v_out_raw"].astype(np.float32)
        else:
            v_out = data["leg_y_v_out_clip"].astype(np.float32)

        Y = np.hstack([
            m_out,
            np.log(np.maximum(v_out, eps_v))
        ]).astype(np.float32)

    elif domain == "info":
        X = np.hstack([
            data["x_m_div_v"],
            data["x_inv_v"],
            data["H_reshpin"],
            data["y_div_sigma2"],
            data["inv_sigma2"],
        ]).astype(np.float32)

        m_out = data["y_out_m"].astype(np.float32)

        # 改成和 legacy 一致：第二维也用 log(v_out)
        if target_v == "raw":
            v_out = data["leg_y_v_out_raw"].astype(np.float32)
        else:
            v_out = data["leg_y_v_out_clip"].astype(np.float32)

        Y = np.hstack([
            m_out,
            np.log(np.maximum(v_out, eps_v))
        ]).astype(np.float32)

    else:
        raise ValueError("domain must be 'legacy' or 'info'")

    return X, Y


# -------------------------
# shallow model
# -------------------------
class ShallowMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims=None, out_dim=2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 64]

        layers = []
        d = in_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(d, h),
                nn.PReLU(num_parameters=1, init=0.1)
            ]
            d = h
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model: nn.Module):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -------------------------
# train/eval
# -------------------------
def train_one(
    domain: str,
    hidden_dims=None,
    epochs=15,
    batch_size=512,
    lr=1e-3,
    wd=1e-5,
    seed=42
):
    X, Y = load_features_targets(NPZ_PATH, domain=domain, target_v="raw")

    X_train, X_val, y_train, y_val = train_test_split(
        X, Y, test_size=0.2, random_state=seed
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_val   = torch.tensor(X_val, dtype=torch.float32)
    y_val   = torch.tensor(y_val, dtype=torch.float32)

    # -------------------------
    # 输入标准化：只用训练集统计量
    # -------------------------
    x_scaler = StandardScalerTorch()
    X_train = x_scaler.fit_transform(X_train)
    X_val   = x_scaler.transform(X_val)

    # -------------------------
    # 输出标准化：只用训练集统计量
    # -------------------------
    y_scaler = StandardScalerTorch()
    y_train = y_scaler.fit_transform(y_train)
    y_val   = y_scaler.transform(y_val)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )

    in_dim = X_train.shape[1]
    model = ShallowMLP(in_dim=in_dim, hidden_dims=hidden_dims, out_dim=2).to(DEVICE)

    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
    loss_fn = nn.MSELoss()

    val_curve_std = []
    val_curve_raw = []
    best = float("inf")
    best_state = None

    print(f"[{domain}] hidden_dims={hidden_dims}, in_dim={in_dim}, params={count_params(model)}")

    for ep in range(1, epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"[{domain}] Ep {ep}/{epochs}", leave=False)

        for xb, yb in pbar:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            pred = model(xb)
            loss = loss_fn(pred, yb)

            opt.zero_grad()
            loss.backward()
            opt.step()

            pbar.set_postfix(loss=float(loss.item()))

        model.eval()
        vloss_std = 0.0
        vloss_raw = 0.0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)

                pred = model(xb)

                # 标准化空间 loss
                loss_std = loss_fn(pred, yb)
                vloss_std += loss_std.item()

                # 原始空间 loss（更直观）
                pred_raw = y_scaler.inverse_transform(pred.cpu()).to(DEVICE)
                yb_raw   = y_scaler.inverse_transform(yb.cpu()).to(DEVICE)
                loss_raw = loss_fn(pred_raw, yb_raw)
                vloss_raw += loss_raw.item()

        vloss_std /= len(val_loader)
        vloss_raw /= len(val_loader)

        val_curve_std.append(vloss_std)
        val_curve_raw.append(vloss_raw)

        sch.step()

        # 用标准化空间 loss 选最优模型
        if vloss_std < best:
            best = vloss_std
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[{domain}] epoch {ep:02d} | "
            f"val_mse_std={vloss_std:.6e} | "
            f"val_mse_raw={vloss_raw:.6e}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, x_scaler, y_scaler, val_curve_std, val_curve_raw, best, in_dim


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    hidden_dims = [12, 8]
    epochs = 15

    model_leg, x_scaler_leg, y_scaler_leg, curve_leg_std, curve_leg_raw, best_leg, dim_leg = train_one(
        "legacy", hidden_dims=hidden_dims, epochs=epochs
    )
    model_inf, x_scaler_inf, y_scaler_inf, curve_inf_std, curve_inf_raw, best_inf, dim_inf = train_one(
        "info", hidden_dims=hidden_dims, epochs=epochs
    )

    print("\n===== Summary =====")
    print(f"legacy: best val mse std = {best_leg:.6e} | in_dim={dim_leg}")
    print(f"info  : best val mse std = {best_inf:.6e} | in_dim={dim_inf}")

    plt.figure(figsize=(10, 4))
    plt.plot(curve_leg_raw, label=f"original domain (best std={best_leg:.2e})")
    plt.plot(curve_inf_raw, label=f"information domain (best std={best_inf:.2e})")
    plt.xlabel("epoch")
    plt.ylabel("val MSE (raw space)")
    plt.yscale("log")
    plt.grid(True, which="both")
    plt.legend()
    plt.tight_layout()
    plt.show()

    torch.save(
        {
            "model": model_leg.state_dict(),
            "x_scaler_mean": x_scaler_leg.mean,
            "x_scaler_std": x_scaler_leg.std,
            "y_scaler_mean": y_scaler_leg.mean,
            "y_scaler_std": y_scaler_leg.std,
        },
        "best_legacy_mlp.pt"
    )

    torch.save(
        {
            "model": model_inf.state_dict(),
            "x_scaler_mean": x_scaler_inf.mean,
            "x_scaler_std": x_scaler_inf.std,
            "y_scaler_mean": y_scaler_inf.mean,
            "y_scaler_std": y_scaler_inf.std,
        },
        "best_info_mlp.pt"
    )

    print("Saved: best_legacy_mlp.pt, best_info_mlp.pt")