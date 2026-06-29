#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_kan_precision14_rawout_weightedloss_npz.py

Input: precision-form features, dimension 14:
  train_eta_center (6), train_lambda (6), y_eta_in (1), y_lambda_in (1)

Target: raw true VN output:
  train_out_m, train_out_v

Output m/v are NOT standardized.
Loss:
  loss = MSE(pred_m, true_m) + v_weight * MSE(pred_v, true_v)

If --v_weight < 0, v_weight is automatically set to Var(m)/Var(v) from training targets.
This balances the influence of m and v without scaling the target values themselves.
"""

import sys
import argparse
from datetime import datetime

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import matplotlib.pyplot as plt
from tqdm import tqdm


class SimpleMLP(nn.Module):
    def __init__(self, in_dim=14, hidden=128, depth=3, out_dim=2):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(depth):
            layers += [nn.Linear(dim, hidden), nn.SiLU()]
            dim = hidden
        layers += [nn.Linear(dim, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(args):
    if args.model == "mlp":
        return SimpleMLP(14, args.mlp_hidden, args.mlp_depth, 2)

    if args.kan_src:
        sys.path.append(args.kan_src)
    from kan import KAN
    return KAN([14, args.hidden, args.hidden, args.hidden, 2])


def weighted_raw_mv_loss(pred_raw, target_raw, v_weight, positive_v=False, var_floor=1e-9):
    pred_m = pred_raw[:, 0]
    true_m = target_raw[:, 0]

    if positive_v:
        pred_v = F.softplus(pred_raw[:, 1]) + var_floor
    else:
        pred_v = pred_raw[:, 1]

    true_v = torch.clamp(target_raw[:, 1], min=var_floor)

    loss_m = torch.mean((pred_m - true_m) ** 2)
    loss_v = torch.mean((pred_v - true_v) ** 2)
    loss = loss_m + float(v_weight) * loss_v
    return loss, loss_m.detach(), loss_v.detach(), pred_v.detach()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="./train_single_file/train_n1000_d7_precision_ALL.npz")
    parser.add_argument("--kan_src", type=str, default=r"J:\program\kan\efficient-kan-master\src\efficient_kan")
    parser.add_argument("--model", type=str, default="kan", choices=["kan", "mlp"])
    parser.add_argument("--hidden", type=int, default=14)
    parser.add_argument("--mlp_hidden", type=int, default=128)
    parser.add_argument("--mlp_depth", type=int, default=3)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_rows", type=int, default=0)

    parser.add_argument("--v_weight", type=float, default=-1.0,
                        help="If <0, automatically use Var(m)/Var(v).")
    parser.add_argument("--positive_v", action="store_true",
                        help="Use softplus on predicted v to force v>0.")
    parser.add_argument("--var_floor", type=float, default=1e-9)

    parser.add_argument("--no_input_scale", action="store_true",
                        help="Disable input StandardScaler. Output is never scaled.")
    parser.add_argument("--out_model", type=str, default="1000_7_precision14_rawout_weightedloss_kan_model.pth")
    parser.add_argument("--out_compare", type=str, default="precision14_rawout_weightedloss_compare.csv")
    parser.add_argument("--compare_num", type=int, default=200)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    start_time = datetime.now()
    print(f"程序开始运行时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"[Info] loading data: {args.data}")
    data = np.load(args.data, allow_pickle=False)

    required = ["train_eta_center", "train_lambda", "y_eta_in", "y_lambda_in", "train_out_m", "train_out_v"]
    for k in required:
        if k not in data.files:
            raise KeyError(f"Missing key={k}. Current keys={data.files}")

    X = np.hstack((
        data["train_eta_center"],
        data["train_lambda"],
        data["y_eta_in"],
        data["y_lambda_in"],
    )).astype(np.float32, copy=False)

    Y = np.hstack((
        data["train_out_m"],
        data["train_out_v"],
    )).astype(np.float32, copy=False)

    print(f"[Info] X shape={X.shape}, Y shape={Y.shape}")
    assert X.shape[1] == 14
    assert Y.shape[1] == 2

    if args.max_rows and 0 < args.max_rows < X.shape[0]:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(X.shape[0], size=args.max_rows, replace=False)
        X = X[idx]
        Y = Y[idx]
        print(f"[Info] sampled max_rows={args.max_rows}, X shape={X.shape}, Y shape={Y.shape}")

    mask = np.isfinite(X).all(axis=1) & np.isfinite(Y).all(axis=1)
    if not np.all(mask):
        print(f"[Warn] remove invalid rows: {np.count_nonzero(~mask)}")
        X = X[mask]
        Y = Y[mask]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=args.test_size, random_state=args.seed
    )

    if args.no_input_scale:
        X_train_n = X_train.astype(np.float32)
        X_test_n = X_test.astype(np.float32)
        x_mean = np.zeros((14,), dtype=np.float32)
        x_scale = np.ones((14,), dtype=np.float32)
        print("[Info] input scaling disabled.")
    else:
        x_scaler = StandardScaler()
        X_train_n = x_scaler.fit_transform(X_train).astype(np.float32)
        X_test_n = x_scaler.transform(X_test).astype(np.float32)
        x_mean = x_scaler.mean_.astype(np.float32)
        x_scale = x_scaler.scale_.astype(np.float32)
        print("[Info] input is standardized. Output m/v is NOT standardized.")

    if args.v_weight < 0:
        var_m = float(np.var(Y_train[:, 0]) + 1e-12)
        var_v = float(np.var(Y_train[:, 1]) + 1e-12)
        v_weight = var_m / var_v
        print(f"[Info] auto v_weight=Var(m)/Var(v)={v_weight:.6e}")
        print(f"       Var(m)={var_m:.6e}, Var(v)={var_v:.6e}")
    else:
        v_weight = float(args.v_weight)
        print(f"[Info] manual v_weight={v_weight:.6e}")

    train_dataset = TensorDataset(
        torch.tensor(X_train_n, dtype=torch.float32),
        torch.tensor(Y_train, dtype=torch.float32),
    )
    test_dataset = TensorDataset(
        torch.tensor(X_test_n, dtype=torch.float32),
        torch.tensor(Y_test, dtype=torch.float32),
    )

    trainloader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True)
    valloader = DataLoader(test_dataset, batch_size=args.batch, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] device={device}")

    model = build_model(args).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma)

    train_losses, val_losses, val_m_losses, val_v_losses = [], [], [], []
    best_val = float("inf")
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        tr_loss_sum = tr_m_sum = tr_v_sum = 0.0
        tr_count = 0

        with tqdm(trainloader, desc=f"Epoch {epoch+1:03d} Train", dynamic_ncols=True, leave=False) as pbar:
            for Xb, Yb in pbar:
                inputs = Xb.to(device, dtype=torch.float32)
                targets = Yb.to(device, dtype=torch.float32)

                optimizer.zero_grad(set_to_none=True)
                pred_raw = model(inputs)
                loss, loss_m, loss_v, _ = weighted_raw_mv_loss(
                    pred_raw, targets, v_weight,
                    positive_v=args.positive_v,
                    var_floor=args.var_floor,
                )
                loss.backward()
                optimizer.step()

                B = inputs.size(0)
                tr_loss_sum += float(loss.item()) * B
                tr_m_sum += float(loss_m.item()) * B
                tr_v_sum += float(loss_v.item()) * B
                tr_count += B
                pbar.set_postfix({
                    "loss": f"{tr_loss_sum/max(1,tr_count):.3e}",
                    "m": f"{tr_m_sum/max(1,tr_count):.3e}",
                    "v": f"{tr_v_sum/max(1,tr_count):.3e}",
                })

        train_loss = tr_loss_sum / max(1, tr_count)
        train_m_mse = tr_m_sum / max(1, tr_count)
        train_v_mse = tr_v_sum / max(1, tr_count)

        model.eval()
        va_loss_sum = va_m_sum = va_v_sum = 0.0
        va_count = 0

        with torch.no_grad():
            for Xb, Yb in valloader:
                inputs = Xb.to(device, dtype=torch.float32)
                targets = Yb.to(device, dtype=torch.float32)
                pred_raw = model(inputs)
                loss, loss_m, loss_v, _ = weighted_raw_mv_loss(
                    pred_raw, targets, v_weight,
                    positive_v=args.positive_v,
                    var_floor=args.var_floor,
                )

                B = inputs.size(0)
                va_loss_sum += float(loss.item()) * B
                va_m_sum += float(loss_m.item()) * B
                va_v_sum += float(loss_v.item()) * B
                va_count += B

        val_loss = va_loss_sum / max(1, va_count)
        val_m_mse = va_m_sum / max(1, va_count)
        val_v_mse = va_v_sum / max(1, va_count)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_m_losses.append(val_m_mse)
        val_v_losses.append(val_v_mse)

        scheduler.step()

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"Epoch {epoch+1:03d} | "
            f"Train raw weighted loss={train_loss:.6e}, m_MSE={train_m_mse:.6e}, v_MSE={train_v_mse:.6e} | "
            f"Val raw weighted loss={val_loss:.6e}, m_MSE={val_m_mse:.6e}, v_MSE={val_v_mse:.6e}"
            + (" *best" if is_best else "")
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    compare_rows = []
    model.eval()
    with torch.no_grad():
        collected = 0
        for Xb, Yb in valloader:
            inputs = Xb.to(device, dtype=torch.float32)
            targets = Yb.to(device, dtype=torch.float32)
            pred_raw = model(inputs)

            pred_m = pred_raw[:, 0]
            if args.positive_v:
                pred_v = F.softplus(pred_raw[:, 1]) + args.var_floor
            else:
                pred_v = pred_raw[:, 1]

            pred_np = torch.stack([pred_m, pred_v], dim=1).cpu().numpy()
            true_np = targets.cpu().numpy()

            for i in range(pred_np.shape[0]):
                pm, pv = float(pred_np[i, 0]), float(pred_np[i, 1])
                tm, tv = float(true_np[i, 0]), float(true_np[i, 1])
                compare_rows.append([pm, tm, pm - tm, pv, tv, pv - tv])
                collected += 1
                if collected >= args.compare_num:
                    break
            if collected >= args.compare_num:
                break

    compare_rows = np.asarray(compare_rows, dtype=np.float64)
    np.savetxt(
        args.out_compare,
        compare_rows,
        delimiter=",",
        header="pred_m,true_m,err_m,pred_v,true_v,err_v",
        comments="",
    )
    print(f"[Compare saved] {args.out_compare}")
    print("[Compare first 5 rows]")
    print(compare_rows[:5])

    ckpt = {
        "model_type": args.model,
        "model_state_best": best_state if best_state is not None else {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "x_scaler_mean": x_mean,
        "x_scaler_scale": x_scale,
        "output_scaled": False,
        "loss": "raw_mse_m_plus_v_weight_raw_mse_v",
        "v_weight": float(v_weight),
        "positive_v": bool(args.positive_v),
        "input_keys": ["train_eta_center", "train_lambda", "y_eta_in", "y_lambda_in"],
        "target_keys": ["train_out_m", "train_out_v"],
        "train_losses": np.asarray(train_losses, dtype=np.float32),
        "val_losses": np.asarray(val_losses, dtype=np.float32),
        "val_m_losses": np.asarray(val_m_losses, dtype=np.float32),
        "val_v_losses": np.asarray(val_v_losses, dtype=np.float32),
        "args": vars(args),
    }
    torch.save(ckpt, args.out_model)
    print(f"[Model saved] {args.out_model}")

    if args.plot:
        plt.figure(figsize=(12, 4))
        plt.plot(range(1, args.epochs + 1), val_losses, label="Val raw weighted loss")
        plt.plot(range(1, args.epochs + 1), train_losses, label="Train raw weighted loss")
        plt.plot(range(1, args.epochs + 1), val_m_losses, label="Val m_MSE")
        plt.plot(range(1, args.epochs + 1), val_v_losses, label="Val v_MSE")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("1000_7 Precision-input Raw-output Weighted Loss")
        plt.legend()
        plt.grid(True)
        plt.show()

    end_time = datetime.now()
    print(f"程序结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {end_time - start_time}")


if __name__ == "__main__":
    main()
