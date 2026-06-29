import argparse
import csv
import json
import math
import random
import sys
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from numpy.lib import format as npy_format
from torch.utils.data import DataLoader, TensorDataset


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "efficient_kan"))
sys.path.insert(0, str(THIS_DIR))

from kan import KAN as SplineKAN  # noqa: E402
from Gauss_KAN import KAN as GaussKAN  # noqa: E402


FEATURE_KEYS = [
    "train_reshapdate_1",
    "train_reshapdate_v",
    "y_reshapin",
    "train_sigma",
]
TARGET_KEYS = [
    "train_reshapoutdate",
    "train_reshapoutV",
]


class StandardScalerNP:
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.mean = None
        self.std = None

    def fit(self, x):
        self.mean = x.mean(axis=0, keepdims=True).astype(np.float32)
        self.std = np.maximum(x.std(axis=0, keepdims=True), self.eps).astype(np.float32)
        return self

    def transform(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)

    def inverse_transform(self, x):
        return (x * self.std + self.mean).astype(np.float32)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def read_npy_header(npz_path, key):
    with zipfile.ZipFile(npz_path) as zf:
        with zf.open(f"{key}.npy") as fp:
            version = npy_format.read_magic(fp)
            shape, fortran_order, dtype = npy_format._read_array_header(fp, version)
            return shape, fortran_order, np.dtype(dtype), fp.tell()


def read_rows_from_npz(npz_path, key, row_ranges):
    """Read selected row ranges from an uncompressed .npz member without loading it all."""
    shape, fortran_order, dtype, data_offset = read_npy_header(npz_path, key)
    if len(shape) != 2:
        raise ValueError(f"{key} must be 2D, got shape={shape}")

    n_rows, n_cols = shape
    rows_total = sum(end - start for start, end in row_ranges)
    out = np.empty((rows_total, n_cols), dtype=dtype)

    with zipfile.ZipFile(npz_path) as zf:
        with zf.open(f"{key}.npy") as fp:
            out_pos = 0
            itemsize = dtype.itemsize

            for start, end in row_ranges:
                if start < 0 or end > n_rows or start >= end:
                    raise ValueError(f"bad row range {(start, end)} for {key} rows={n_rows}")
                count = end - start

                if fortran_order:
                    for col in range(n_cols):
                        offset = data_offset + (col * n_rows + start) * itemsize
                        fp.seek(offset)
                        buf = fp.read(count * itemsize)
                        out[out_pos : out_pos + count, col] = np.frombuffer(buf, dtype=dtype, count=count)
                else:
                    offset = data_offset + start * n_cols * itemsize
                    fp.seek(offset)
                    buf = fp.read(count * n_cols * itemsize)
                    out[out_pos : out_pos + count] = np.frombuffer(buf, dtype=dtype, count=count * n_cols).reshape(
                        count, n_cols
                    )

                out_pos += count

    return out


def make_row_ranges(total_rows, sample_rows, chunks, seed):
    if sample_rows > total_rows:
        raise ValueError(f"sample_rows={sample_rows} exceeds total_rows={total_rows}")

    chunks = max(1, min(chunks, sample_rows))
    base = sample_rows // chunks
    extra = sample_rows % chunks
    rng = np.random.default_rng(seed)
    stride = max(1, total_rows // chunks)
    ranges = []

    for i in range(chunks):
        count = base + (1 if i < extra else 0)
        left = i * stride
        right = min(total_rows - count, (i + 1) * stride - count)
        if right < left:
            start = min(left, total_rows - count)
        else:
            start = int(rng.integers(left, right + 1))
        ranges.append((start, start + count))

    return sorted(ranges)


def load_vn_sample(npz_path, sample_rows, chunks, sample_seed):
    shape, _, _, _ = read_npy_header(npz_path, FEATURE_KEYS[0])
    total_rows = shape[0]
    row_ranges = make_row_ranges(total_rows, sample_rows, chunks, sample_seed)

    features = [read_rows_from_npz(npz_path, key, row_ranges) for key in FEATURE_KEYS]
    targets = [read_rows_from_npz(npz_path, key, row_ranges) for key in TARGET_KEYS]

    x = np.hstack(features).astype(np.float32)
    y = np.hstack(targets).astype(np.float32)

    perm = np.random.default_rng(sample_seed + 1009).permutation(x.shape[0])
    return x[perm], y[perm], row_ranges, total_rows


def split_and_scale(x, y, val_ratio, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(x.shape[0])
    val_count = int(round(x.shape[0] * val_ratio))
    val_idx = idx[:val_count]
    train_idx = idx[val_count:]

    x_train_raw, x_val_raw = x[train_idx], x[val_idx]
    y_train_raw, y_val_raw = y[train_idx], y[val_idx]

    x_scaler = StandardScalerNP().fit(x_train_raw)
    y_scaler = StandardScalerNP().fit(y_train_raw)

    x_train = x_scaler.transform(x_train_raw)
    x_val = x_scaler.transform(x_val_raw)
    y_train = y_scaler.transform(y_train_raw)
    y_val = y_scaler.transform(y_val_raw)

    return x_train, x_val, y_train, y_val, y_train_raw, y_val_raw, x_scaler, y_scaler


def make_model(kind, in_dim, hidden, out_dim, grid_size, spline_order, grid_range):
    layers = [in_dim] + list(hidden) + [out_dim]
    if kind == "KAN":
        return SplineKAN(
            layers,
            grid_size=grid_size,
            spline_order=spline_order,
            grid_range=grid_range,
        )
    if kind == "GKAN":
        return GaussKAN(
            layers,
            grid_size=grid_size,
            grid_range=grid_range,
            normalize_basis=True,
            learnable_sigma=True,
            per_feature_sigma=True,
        )
    raise ValueError(kind)


def evaluate(model, loader, y_scaler, device):
    model.eval()
    loss_fn = nn.MSELoss(reduction="sum")
    total_std = 0.0
    preds = []
    ys = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            total_std += loss_fn(pred, yb).item()
            preds.append(pred.cpu().numpy())
            ys.append(yb.cpu().numpy())

    pred_std = np.vstack(preds)
    y_std = np.vstack(ys)
    pred_raw = y_scaler.inverse_transform(pred_std)
    y_raw = y_scaler.inverse_transform(y_std)
    err = pred_raw - y_raw

    mse_each = (err**2).mean(axis=0)
    mae_each = np.abs(err).mean(axis=0)
    denom = np.maximum(((y_raw - y_raw.mean(axis=0, keepdims=True)) ** 2).sum(axis=0), 1e-12)
    r2_each = 1.0 - ((err**2).sum(axis=0) / denom)

    return {
        "mse_std": total_std / y_std.size,
        "mse_raw": float((err**2).mean()),
        "mae_raw": float(np.abs(err).mean()),
        "mse_m": float(mse_each[0]),
        "mse_v": float(mse_each[1]),
        "mae_m": float(mae_each[0]),
        "mae_v": float(mae_each[1]),
        "r2_m": float(r2_each[0]),
        "r2_v": float(r2_each[1]),
    }


def train_one(kind, seed, tensors, y_scaler, args, device):
    set_seed(seed)
    x_train, x_val, y_train, y_val = tensors

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val)),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = make_model(
        kind=kind,
        in_dim=x_train.shape[1],
        hidden=args.hidden,
        out_dim=y_train.shape[1],
        grid_size=args.grid_size,
        spline_order=args.spline_order,
        grid_range=[-args.grid_abs, args.grid_abs],
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_gamma)
    loss_fn = nn.MSELoss()
    best = None
    curve = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
            train_count += xb.size(0)

        metrics = evaluate(model, val_loader, y_scaler, device)
        metrics["epoch"] = epoch
        metrics["train_mse_std"] = train_loss / train_count
        curve.append(metrics)

        if best is None or metrics["mse_std"] < best["mse_std"]:
            best = dict(metrics)

        scheduler.step()
        print(
            f"{kind} seed={seed} epoch={epoch:02d} "
            f"train_std={metrics['train_mse_std']:.6e} "
            f"val_std={metrics['mse_std']:.6e} "
            f"val_raw={metrics['mse_raw']:.6e}"
        )

    best["kind"] = kind
    best["seed"] = seed
    best["params"] = count_params(model)
    best["seconds"] = time.time() - started
    return best, curve


def save_outputs(results, curves, metadata, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "kan_vs_gkan_vn_8_3_metrics.csv"
    json_path = out_dir / "kan_vs_gkan_vn_8_3_metadata.json"
    fig_path = out_dir / "kan_vs_gkan_vn_8_3_loss.png"

    fieldnames = [
        "kind",
        "seed",
        "params",
        "epoch",
        "mse_std",
        "train_mse_std",
        "mse_raw",
        "mae_raw",
        "mse_m",
        "mse_v",
        "mae_m",
        "mae_v",
        "r2_m",
        "r2_v",
        "seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    plt.figure(figsize=(9, 5))
    for (kind, seed), rows in curves.items():
        xs = [r["epoch"] for r in rows]
        ys = [r["mse_std"] for r in rows]
        plt.plot(xs, ys, marker="o", linewidth=1.5, label=f"{kind} seed={seed}")
    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE (standardized target)")
    plt.title("KAN vs GKAN on 8_3 variable-node fitting")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=160)
    plt.close()

    return csv_path, json_path, fig_path


def summarize(results):
    by_kind = {}
    for row in results:
        by_kind.setdefault(row["kind"], []).append(row)

    print("\nBest validation metrics per run:")
    print("kind,seed,params,best_epoch,mse_std,mse_raw,mae_raw,mse_m,mse_v,r2_m,r2_v")
    for row in results:
        print(
            f"{row['kind']},{row['seed']},{row['params']},{row['epoch']},"
            f"{row['mse_std']:.6e},{row['mse_raw']:.6e},{row['mae_raw']:.6e},"
            f"{row['mse_m']:.6e},{row['mse_v']:.6e},{row['r2_m']:.6f},{row['r2_v']:.6f}"
        )

    print("\nMean over seeds:")
    for kind, rows in sorted(by_kind.items()):
        keys = ["mse_std", "mse_raw", "mae_raw", "mse_m", "mse_v", "r2_m", "r2_v"]
        vals = {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
        msg = [f"{kind}: n={len(rows)} params={rows[0]['params']}"]
        for k in keys:
            mean = vals[k].mean()
            std = vals[k].std(ddof=0)
            msg.append(f"{k}={mean:.6e}+/-{std:.2e}")
        print(" | ".join(msg))

    if "KAN" in by_kind and "GKAN" in by_kind:
        kan = np.array([r["mse_std"] for r in by_kind["KAN"]], dtype=float).mean()
        gkan = np.array([r["mse_std"] for r in by_kind["GKAN"]], dtype=float).mean()
        improvement = (kan - gkan) / kan * 100.0
        print(f"\nGKAN standardized-MSE improvement vs KAN: {improvement:.2f}%")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, default=THIS_DIR / "8_3_train_data.npz")
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR / "compare_results")
    parser.add_argument("--sample-rows", type=int, default=24000)
    parser.add_argument("--chunks", type=int, default=48)
    parser.add_argument("--sample-seed", type=int, default=20260610)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden", type=int, nargs="+", default=[24, 24])
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--spline-order", type=int, default=3)
    parser.add_argument("--grid-abs", type=float, default=3.5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-gamma", type=float, default=0.92)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"device={device}")
    print(f"loading sample from {args.npz}")

    x, y, row_ranges, total_rows = load_vn_sample(
        args.npz,
        sample_rows=args.sample_rows,
        chunks=args.chunks,
        sample_seed=args.sample_seed,
    )
    split = split_and_scale(x, y, args.val_ratio, args.sample_seed + 17)
    x_train, x_val, y_train, y_val, _, _, _, y_scaler = split
    tensors = (x_train, x_val, y_train, y_val)

    metadata = {
        "npz": str(args.npz),
        "total_rows": total_rows,
        "sample_rows": args.sample_rows,
        "chunks": args.chunks,
        "sample_seed": args.sample_seed,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden": args.hidden,
        "grid_size": args.grid_size,
        "spline_order": args.spline_order,
        "grid_range": [-args.grid_abs, args.grid_abs],
        "feature_keys": FEATURE_KEYS,
        "target_keys": TARGET_KEYS,
        "row_ranges": row_ranges,
        "device": str(device),
        "target_mean": y_scaler.mean.tolist(),
        "target_std": y_scaler.std.tolist(),
    }

    print(f"sample x={x.shape} y={y.shape} train={x_train.shape[0]} val={x_val.shape[0]}")
    print(f"target mean={metadata['target_mean']} std={metadata['target_std']}")

    results = []
    curves = {}
    for seed in args.seeds:
        for kind in ["KAN", "GKAN"]:
            best, curve = train_one(kind, seed, tensors, y_scaler, args, device)
            results.append(best)
            curves[(kind, seed)] = curve

    csv_path, json_path, fig_path = save_outputs(results, curves, metadata, args.out_dir)
    summarize(results)
    print(f"\nsaved metrics: {csv_path}")
    print(f"saved metadata: {json_path}")
    print(f"saved figure: {fig_path}")


if __name__ == "__main__":
    main()
