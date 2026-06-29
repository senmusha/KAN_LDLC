import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

NPZ_PATH = "train_data_both_domains_n100_d5.npz"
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

    def fit_transform(self, x: torch.Tensor):
        self.fit(x)
        return self.transform(x)

# -------------------------
# dataset builder
# -------------------------
def load_features_targets(npz_path: str, domain: str = "legacy", target_v: str = "raw"):
    """
    domain:
      - "legacy": [leg_m_center, leg_v, leg_h, leg_y, leg_sigma2]
      - "info"  : [x_m_div_v, x_inv_v, leg_h(or H_reshpin), y_div_sigma2, inv_sigma2]
      - "rel"   : [rel_m_center, leg_v, leg_h, leg_sigma2]   (不再输入 y)

    target:
      - 输出固定为 2 维:
          mean_target + variance_target
        legacy/info: (m_out, log(v_out))
        rel        : (m_out - y, log(v_out))
      target_v: "raw" or "clip"
    """
    data = np.load(npz_path)
    d = int(data["d"])
    dm1 = d - 1
    eps_v = 1e-9

    # ---------- normalize domain string ----------
    if isinstance(domain, str):
        dl = domain.lower()
        if dl.endswith("legacy"):
            domain = "legacy"
        elif dl.endswith("info"):
            domain = "info"
        elif dl.endswith("rel"):
            domain = "rel"

    # choose v_out
    if target_v == "raw":
        v_out = data["leg_y_v_out_raw"].astype(np.float32)
    else:
        v_out = data["leg_y_v_out_clip"].astype(np.float32)
    logv_out = np.log(np.maximum(v_out, eps_v)).astype(np.float32)

    # choose mean targets
    m_out = data["leg_y_m_out"].astype(np.float32)  # 标准输出均值
    if "rel_y_m_out" in data.files:
        m_out_rel = data["rel_y_m_out"].astype(np.float32)  # 输出均值减y
    else:
        m_out_rel = None

    if domain == "legacy":
        X = np.hstack([
            data["leg_m_center"],
            data["leg_v"],
            data["leg_h"],
            data["leg_y"],
            data["leg_sigma2"],
        ]).astype(np.float32)
        Y = np.hstack([m_out, logv_out]).astype(np.float32)

    elif domain == "info":
        # h 你这里重复存了：H_reshpin 和 leg_h，本质一样。优先用 leg_h。
        h_in = data["leg_h"].astype(np.float32) if "leg_h" in data.files else data["H_reshpin"].astype(np.float32)

        X = np.hstack([
            data["x_m_div_v"],       # (d-1)
            data["x_inv_v"],         # (d-1)
            h_in,                    # (d-1)
            data["y_div_sigma2"],    # (1)
            data["inv_sigma2"],      # (1)
        ]).astype(np.float32)

        # target 用 (m_out, log(v_out)) ——最稳定、和 legacy 可比
        Y = np.hstack([m_out, logv_out]).astype(np.float32)

    elif domain == "rel":
        # rel 输入：均值(others)-y + 方差 + h + sigma2 （不输入 y）
        X = np.hstack([
            data["rel_m_center"],    # (d-1)
            data["leg_v"],           # (d-1)
            data["leg_h"],           # (d-1)
            data["leg_sigma2"],      # (1)
        ]).astype(np.float32)

        if m_out_rel is None:
            raise ValueError("npz has no rel_y_m_out, please regenerate data with rel enabled.")
        Y = np.hstack([m_out_rel, logv_out]).astype(np.float32)

    else:
        raise ValueError("domain must be 'legacy' or 'info' or 'rel' (suffix like '100_5_legacy' also ok)")

    return X, Y


# -------------------------
# shallow model (same structure, different input dim)
# -------------------------
class ShallowMLP(nn.Module):
    def __init__(self, in_dim: int, hidden=64, depth=2, out_dim=2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.PReLU(num_parameters=1, init=0.05)]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# -------------------------
# train/eval
# -------------------------
def train_one(domain: str, depth=2, hidden=64, epochs=15, batch_size=512, lr=1e-3, wd=1e-4, seed=42):
    X, Y = load_features_targets(NPZ_PATH, domain=domain, target_v="raw")

    X_train, X_val, y_train, y_val = train_test_split(
        X, Y, test_size=0.2, random_state=seed
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_val   = torch.tensor(X_val, dtype=torch.float32)
    y_val   = torch.tensor(y_val, dtype=torch.float32)


    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader   = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False, drop_last=False)

    in_dim = X_train.shape[1]
    model = ShallowMLP(in_dim=in_dim, hidden=hidden, depth=depth, out_dim=2).to(DEVICE)

    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = optim.lr_scheduler.ExponentialLR(opt, gamma=0.85)
    loss_fn = nn.MSELoss()

    val_curve = []
    best = float("inf")
    best_state = None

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
        vloss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                pred = model(xb)
                vloss += loss_fn(pred, yb).item()
        vloss /= len(val_loader)
        val_curve.append(vloss)
        sch.step()

        if vloss < best:
            best = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"[{domain}] epoch {ep:02d} val_mse={vloss:.6e}")

    # restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, val_curve, best, in_dim

if __name__ == "__main__":
    # 你可以改 depth=1/2/3 来做“浅层网络”对比
    depth = 2
    hidden = 16
    epochs = 15

    model_leg,  curve_leg, best_leg, dim_leg = train_one("legacy", depth=depth, hidden=hidden, epochs=epochs)
    model_inf,  curve_inf, best_inf, dim_inf = train_one("info", depth=depth, hidden=hidden, epochs=epochs)
    model_rel,  curve_rel, best_rel, dim_rel = train_one("rel", depth=depth, hidden=hidden, epochs=epochs)

    print("\n===== Summary =====")
    print(f"legacy: best val mse = {best_leg:.6e} | in_dim={dim_leg}")
    print(f"info  : best val mse = {best_inf:.6e} | in_dim={dim_inf}")

    plt.figure(figsize=(10, 4))

    plt.plot(curve_leg, label=f"Original domain (best={best_leg:.2e})")
    plt.plot(curve_inf, label=f"Information domain (best={best_inf:.2e})")
    plt.plot(curve_rel, label=f"Relative mean domain (best={best_rel:.2e})")

    plt.xlabel("epoch")
    plt.ylabel("val MSE")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("100_5_three_domain_compare.png", dpi=300)
    plt.show()

    torch.save(
        {
            "model": model_leg.state_dict(),

        },
        "100_5_best_legacy_mlp.pt"
    )

    torch.save(
        {
            "model": model_inf.state_dict(),
        },
        "100_5_best_info_mlp.pt"
    )

    torch.save(
        {
            "model": model_rel.state_dict(),
        },
        "100_5_best_rel_mlp.pt"
    )

    print("Saved models:")
    print("  100_5_best_legacy_mlp.pt")
    print("  100_5_best_info_mlp.pt")
    print("  100_5_best_rel_mlp.pt")

