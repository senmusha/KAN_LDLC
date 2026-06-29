# gen_ldlc_trace_gpu_single_h5_n1000_d7.py
# ------------------------------------------------------------
# 目标：
# 1) 只按边(edge)计算（E=n*d），避免 n×n dense
# 2) CN+VN 全部用 GPU (PyTorch)；仅 LU 求解 Hx=b 在 CPU (scipy.splu)
# 3) legacy + info + rel-mean 三套数据都存
# 4) 输出一个 HDF5 文件（单文件、少文件）
# ------------------------------------------------------------

import os
import math
import numpy as np
import scipy.io
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from datetime import datetime

import torch
import h5py

# =========================
# Config
# =========================
MAT_PATH = "ldlc_n1000_d7_alpha0p857.mat"
MAT_KEY  = "H"

OUT_H5   = "train_all_n1000_d7.h5"  # 单文件输出
ROMDOM_B_TIMES = 20
ITER_LIMIT = 10
VNR_DB = np.linspace(0.0, 1.75, 4, dtype=np.float64)  # 4 levels

B_RANGE = (-2, 3)   # randint low=-2 high=3 -> [-2,2]
EPS_V = 1e-9
VAR_FLOOR = 1e-3

# VN batch size（GPU 上控制显存）
VN_CHUNK = 128

# HDF5 压缩：lzf 更快；gzip 更小但慢
H5_COMPRESSION = "lzf"  # or "gzip"
GZIP_LEVEL = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

LOG_2PI = math.log(2.0 * math.pi)
LOG_3   = math.log(3.0)

# =========================
# Utils: permutation parity & sparse det
# =========================
def _perm_parity(p: np.ndarray) -> int:
    n = len(p)
    vis = np.zeros(n, dtype=np.bool_)
    parity = 0
    for i in range(n):
        if vis[i]:
            continue
        j = i
        cycle = 0
        while not vis[j]:
            vis[j] = True
            j = p[j]
            cycle += 1
        if cycle > 0:
            parity ^= ((cycle - 1) & 1)
    return parity

def sparse_logabsdet_and_sign(H_csc: sp.csc_matrix):
    lu = splu(H_csc)
    Udiag = lu.U.diagonal()
    if np.any(Udiag == 0):
        raise ValueError("U has zero diagonal -> det=0? H seems singular.")
    logabsdet = np.sum(np.log(np.abs(Udiag)))

    neg = np.sum(Udiag < 0)
    sign_diag = -1 if (neg & 1) else 1
    sign_perm_r = -1 if (_perm_parity(lu.perm_r) & 1) else 1
    sign_perm_c = -1 if (_perm_parity(lu.perm_c) & 1) else 1
    sign_det = sign_diag * sign_perm_r * sign_perm_c
    return sign_det, logabsdet, lu

# =========================
# Precompute: combinations for 3^(d-1)
# =========================
def build_comb_idx(d: int, device):
    """
    comb_idx: (K, d-1) with entries in {0,1,2}
    K = 3^(d-1)
    """
    K = 3 ** (d - 1)
    # 用 base-3 枚举，避免 itertools 慢
    comb = np.zeros((K, d - 1), dtype=np.int64)
    for k in range(K):
        x = k
        for j in range(d - 2, -1, -1):
            comb[k, j] = x % 3
            x //= 3
    comb_t = torch.from_numpy(comb).to(device=device, dtype=torch.long)
    return comb_t  # (K, d-1)

def build_oth_idx(d: int, device):
    """
    oth_idx_mat: (d, d-1), oth indices for each target edge t
    """
    oth = np.zeros((d, d - 1), dtype=np.int64)
    for t in range(d):
        arr = [k for k in range(d) if k != t]
        oth[t, :] = np.array(arr, dtype=np.int64)
    return torch.from_numpy(oth).to(device=device, dtype=torch.long)

# =========================
# Gaussian multiply in log domain (vectorized)
# N(m1,v1)*N(m2,v2) -> N(m,v) * exp(logc)
# =========================
@torch.no_grad()
def gauss_mult_log(m1, v1, logc1, m2, v2, logc2):
    # v = 1/(1/v1 + 1/v2)
    v1 = torch.clamp(v1, min=EPS_V)
    v2 = torch.clamp(v2, min=EPS_V)
    invv = (1.0 / v1) + (1.0 / v2)
    v = 1.0 / invv
    m = v * (m1 / v1 + m2 / v2)

    s = v1 + v2
    s = torch.clamp(s, min=EPS_V)
    logc = logc1 + logc2 - 0.5 * (LOG_2PI + torch.log(s)) - (m1 - m2) ** 2 / (2.0 * s)
    return m, v, logc

# =========================
# CN update on GPU via scatter_add
# Inputs: q_m, q_v shape (n,d)
# row_idx shape (n,d) long, h shape (n,d)
# =========================
@torch.no_grad()
def cn_update(q_m, q_v, row_idx, h, n):
    h2 = h * h
    qm_flat = q_m.reshape(-1)
    qv_flat = q_v.reshape(-1)
    h_flat  = h.reshape(-1)
    h2_flat = h2.reshape(-1)
    row_flat = row_idx.reshape(-1)

    # sum over rows: Σ h*qm ; Σ h^2*qv
    sum_m = torch.zeros((n,), device=q_m.device, dtype=q_m.dtype)
    sum_v = torch.zeros((n,), device=q_m.device, dtype=q_m.dtype)
    sum_m.scatter_add_(0, row_flat, h_flat * qm_flat)
    sum_v.scatter_add_(0, row_flat, h2_flat * qv_flat)

    # r_m = -(sum_m - h*qm)/h
    rm_flat = -(sum_m[row_flat] - h_flat * qm_flat) / h_flat
    # r_v = (sum_v - h^2*qv)/h^2
    rv_flat = (sum_v[row_flat] - h2_flat * qv_flat) / h2_flat

    r_m = rm_flat.reshape_as(q_m)
    r_v = rv_flat.reshape_as(q_v)
    r_v = torch.clamp(r_v, min=EPS_V)
    return r_m, r_v

# =========================
# VN update (3-Gauss) on GPU for a chunk of variables
# Inputs:
#   y:   (B,)
#   rm:  (B,d)
#   rv:  (B,d)
#   h:   (B,d)
# Output:
#   m_out: (B,d)
#   v_raw: (B,d)   (before clip)
#   v_clip:(B,d)   (after clip)
#   m_center:(B,d) (center component mean)
# =========================
@torch.no_grad()
def vn_update_chunk(y, sigma2, rm, rv, h, comb_idx, oth_idx_mat):
    B, d = rm.shape
    K = comb_idx.shape[0]
    # offsets [-1,0,1]
    offsets = torch.tensor([-1.0, 0.0, 1.0], device=rm.device, dtype=rm.dtype)

    # b_e = round(h*(y-rm))
    b_e = torch.round(h * (y[:, None] - rm))

    # m_e = rm + (b_e + offset)/h
    m_e = rm[:, :, None] + (b_e[:, :, None] + offsets[None, None, :]) / h[:, :, None]
    v_e = rv[:, :, None].expand(-1, -1, 3)

    # center mean per edge
    m_center = m_e[:, :, 1]  # (B,d)

    # initial logc is log(1/3)
    logc_e = torch.full_like(m_e, fill_value=-LOG_3)

    # prepare output
    m_out = torch.empty((B, d), device=rm.device, dtype=rm.dtype)
    v_raw = torch.empty((B, d), device=rm.device, dtype=rm.dtype)

    # transpose comb for gather shape: (d-1, K)
    comb_T = comb_idx.t().contiguous()  # (d-1, K)

    for t in range(d):
        oth = oth_idx_mat[t]  # (d-1,)
        # (B, d-1, 3)
        m_oth = m_e[:, oth, :]
        v_oth = v_e[:, oth, :]
        lc_oth = logc_e[:, oth, :]

        # gather according to comb
        idx = comb_T[None, :, :].expand(B, -1, -1)  # (B, d-1, K)
        m_sel = torch.gather(m_oth, 2, idx)
        v_sel = torch.gather(v_oth, 2, idx)
        lc_sel = torch.gather(lc_oth, 2, idx)

        # reduce across (d-1) gaussians
        m_cur = m_sel[:, 0, :]   # (B,K)
        v_cur = v_sel[:, 0, :]
        lc_cur = lc_sel[:, 0, :]

        for p in range(1, d - 1):
            m2 = m_sel[:, p, :]
            v2 = v_sel[:, p, :]
            lc2 = lc_sel[:, p, :]
            m_cur, v_cur, lc_cur = gauss_mult_log(m_cur, v_cur, lc_cur, m2, v2, lc2)

        # multiply with N(y, sigma2)
        m_y = y[:, None].expand(B, K)
        v_y = torch.full_like(v_cur, fill_value=float(sigma2))
        lc_y = torch.zeros_like(lc_cur)

        m_fin, v_fin, lc_fin = gauss_mult_log(m_cur, v_cur, lc_cur, m_y, v_y, lc_y)

        # normalize weights
        w = torch.softmax(lc_fin, dim=1)  # (B,K)

        # moment matching
        mout = torch.sum(w * m_fin, dim=1)  # (B,)
        second = torch.sum(w * (m_fin * m_fin + v_fin), dim=1)
        vout = second - mout * mout
        vout = torch.clamp(vout, min=EPS_V)

        m_out[:, t] = mout
        v_raw[:, t] = vout

    v_clip = torch.clamp(v_raw, min=VAR_FLOOR)
    return m_out, v_raw, v_clip, m_center

# =========================
# HDF5 helpers
# =========================
def _create_ds(f, name, shape, dtype=np.float32):
    if H5_COMPRESSION == "gzip":
        return f.create_dataset(
            name, shape=shape, dtype=dtype,
            chunks=(min(65536, shape[0]),) + shape[1:],
            compression="gzip", compression_opts=GZIP_LEVEL
        )
    elif H5_COMPRESSION == "lzf":
        return f.create_dataset(
            name, shape=shape, dtype=dtype,
            chunks=(min(65536, shape[0]),) + shape[1:],
            compression="lzf"
        )
    else:
        return f.create_dataset(
            name, shape=shape, dtype=dtype,
            chunks=(min(65536, shape[0]),) + shape[1:]
        )

# =========================
# Main
# =========================
def main():
    start_time = datetime.now()
    print(f"start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"DEVICE = {DEVICE}")

    # -------- 1) load H --------
    mat = scipy.io.loadmat(MAT_PATH, variable_names=[MAT_KEY])
    H_raw = mat[MAT_KEY]
    if sp.issparse(H_raw):
        H_csc = H_raw.tocsc().astype(np.float64)
    else:
        H_csc = sp.csc_matrix(np.array(H_raw, dtype=np.float64))

    m, n = H_csc.shape
    assert m == n, f"H must be square, got {m}x{n}"
    print(f"Loaded H: {n}x{n}, nnz={H_csc.nnz}")

    col_deg = np.diff(H_csc.indptr)
    d = int(col_deg.max())
    print(f"Inferred d={d}, min_deg={col_deg.min()}, max_deg={col_deg.max()}")
    if not np.all(col_deg == d):
        raise ValueError("Column degree is not regular.")
    if H_csc.nnz != n * d:
        raise ValueError(f"Expect nnz=n*d, got nnz={H_csc.nnz}, n*d={n*d}")

    # -------- 2) LU for det + solve Hx=b --------
    print("Factorizing H (splu) ...")
    sign_det, logabsdet, lu = sparse_logabsdet_and_sign(H_csc)
    print(f"det sign={sign_det}, log|det(H)|={logabsdet:.6f}")

    # -------- 3) sigma2 levels --------
    V = np.exp(-(2.0 / n) * logabsdet)
    sigma2_levels = (V / (2.0 * np.pi * np.e)) * (10.0 ** (-VNR_DB / 10.0))
    sigma2_levels = sigma2_levels.astype(np.float64)
    print(f"V={V:.6e}")
    print("sigma2 levels:", [f"{x:.3e}" for x in sigma2_levels])

    num_levels = len(sigma2_levels)
    rows_per_iter = n * d
    rows_per_pack = ITER_LIMIT * rows_per_iter
    num_packs = num_levels * ROMDOM_B_TIMES
    total_rows = num_packs * rows_per_pack
    print(f"rows_per_iter={rows_per_iter}, rows_per_pack={rows_per_pack}, num_packs={num_packs}, total_rows={total_rows}")

    # -------- 4) build edge arrays (column-wise) --------
    # CSC indices/data are concatenated by columns; regular => reshape to (n,d)
    row_idx_col = H_csc.indices.astype(np.int64).reshape(n, d)
    h_col = H_csc.data.astype(np.float64).reshape(n, d)

    # move to GPU
    row_idx_t = torch.from_numpy(row_idx_col).to(device=DEVICE, dtype=torch.long)
    h_t = torch.from_numpy(h_col).to(device=DEVICE, dtype=DTYPE)

    comb_idx = build_comb_idx(d, DEVICE)       # (K, d-1)
    oth_idx_mat = build_oth_idx(d, DEVICE)     # (d, d-1)

    # -------- 5) open HDF5 (single file) --------
    if os.path.exists(OUT_H5):
        print(f"[Warn] {OUT_H5} exists, will overwrite.")
        os.remove(OUT_H5)

    f = h5py.File(OUT_H5, "w")

    # metadata
    f.create_dataset("n", data=np.int32(n))
    f.create_dataset("d", data=np.int32(d))
    f.create_dataset("iter_limit", data=np.int32(ITER_LIMIT))
    f.create_dataset("romdom_b_times", data=np.int32(ROMDOM_B_TIMES))
    f.create_dataset("vnr_db", data=VNR_DB.astype(np.float32))
    f.create_dataset("sigma2_levels", data=sigma2_levels.astype(np.float32))

    f.create_dataset("lvl_id", shape=(total_rows,), dtype=np.int16)
    f.create_dataset("b_id",   shape=(total_rows,), dtype=np.int16)
    f.create_dataset("it_id",  shape=(total_rows,), dtype=np.int16)

    # legacy
    _create_ds(f, "leg_m_center", (total_rows, d-1))
    _create_ds(f, "leg_v",        (total_rows, d-1))
    _create_ds(f, "leg_h",        (total_rows, d-1))
    _create_ds(f, "leg_y",        (total_rows, 1))
    _create_ds(f, "leg_sigma2",   (total_rows, 1))
    _create_ds(f, "leg_y_m_out",      (total_rows, 1))
    _create_ds(f, "leg_y_v_out_raw",  (total_rows, 1))
    _create_ds(f, "leg_y_v_out_clip", (total_rows, 1))

    # rel-mean
    _create_ds(f, "rel_m_center", (total_rows, d-1))
    _create_ds(f, "rel_y_m_out",  (total_rows, 1))

    # info/domain
    _create_ds(f, "x_m_div_v", (total_rows, d-1))
    _create_ds(f, "x_logv",    (total_rows, d-1))
    _create_ds(f, "x_inv_v",   (total_rows, d-1))
    _create_ds(f, "H_reshpin", (total_rows, d-1))

    _create_ds(f, "y_div_sigma2", (total_rows, 1))
    _create_ds(f, "log_sigma2",   (total_rows, 1))
    _create_ds(f, "inv_sigma2",   (total_rows, 1))

    _create_ds(f, "y_out_m",      (total_rows, 1))
    _create_ds(f, "y_out_logv",   (total_rows, 1))
    _create_ds(f, "y_out_inv_v",  (total_rows, 1))

    # -------- 6) generation loop (GPU compute) --------
    global_ptr = 0

    torch.manual_seed(1234)
    np.random.seed(1234)

    with torch.no_grad():
        for lvl, sigma2 in enumerate(sigma2_levels):
            sigma2 = float(sigma2)
            inv_sig = 1.0 / max(sigma2, 1e-12)
            log_sig = math.log(max(sigma2, 1e-12))

            print(f"\n[Level {lvl:02d}] sigma2={sigma2:.3e}")

            for bi in range(ROMDOM_B_TIMES):
                # ---- sample b (CPU) ----
                b = np.random.randint(B_RANGE[0], B_RANGE[1], size=n).astype(np.float64)

                # ---- solve Hx=b (CPU) ----
                x = lu.solve(b).astype(np.float32)

                # ---- y on GPU ----
                x_t = torch.from_numpy(x).to(device=DEVICE, dtype=DTYPE)
                noise = torch.randn((n,), device=DEVICE, dtype=DTYPE)
                y_t = x_t + math.sqrt(sigma2) * noise  # (n,)

                # init q_m/q_v on edges (n,d)
                q_m = y_t[:, None].expand(n, d).contiguous()
                q_v = torch.full((n, d), fill_value=sigma2, device=DEVICE, dtype=DTYPE)

                for it in range(ITER_LIMIT):
                    # CN update
                    r_m, r_v = cn_update(q_m, q_v, row_idx_t, h_t, n)

                    # VN update (chunked over variables)
                    m_out_all = torch.empty((n, d), device=DEVICE, dtype=DTYPE)
                    v_raw_all = torch.empty((n, d), device=DEVICE, dtype=DTYPE)
                    v_clip_all = torch.empty((n, d), device=DEVICE, dtype=DTYPE)
                    m_center_all = torch.empty((n, d), device=DEVICE, dtype=DTYPE)

                    for s in range(0, n, VN_CHUNK):
                        e = min(s + VN_CHUNK, n)
                        y_c = y_t[s:e]
                        rm_c = r_m[s:e]
                        rv_c = r_v[s:e]
                        h_c  = h_t[s:e]
                        m_out_c, v_raw_c, v_clip_c, m_center_c = vn_update_chunk(
                            y_c, sigma2, rm_c, rv_c, h_c, comb_idx, oth_idx_mat
                        )
                        m_out_all[s:e] = m_out_c
                        v_raw_all[s:e] = v_raw_c
                        v_clip_all[s:e] = v_clip_c
                        m_center_all[s:e] = m_center_c

                    # set next messages
                    q_m = m_out_all
                    q_v = v_clip_all

                    # ---- build per-row tensors (n*d rows) ----
                    # oth gather -> (n,d,d-1)
                    m_center_oth = m_center_all[:, oth_idx_mat]  # (n,d,d-1)
                    v_oth = r_v[:, oth_idx_mat]                  # VN input v (others)
                    h_oth = h_t[:, oth_idx_mat]

                    # flatten row-wise: i major, t minor
                    m_center_oth_f = m_center_oth.reshape(rows_per_iter, d-1)
                    v_oth_f        = v_oth.reshape(rows_per_iter, d-1)
                    h_oth_f        = h_oth.reshape(rows_per_iter, d-1)

                    y_rep   = y_t[:, None].expand(n, d).reshape(rows_per_iter, 1)
                    sig_rep = torch.full((rows_per_iter, 1), sigma2, device=DEVICE, dtype=DTYPE)

                    m_out_f   = m_out_all.reshape(rows_per_iter, 1)
                    v_raw_f   = v_raw_all.reshape(rows_per_iter, 1)
                    v_clip_f  = v_clip_all.reshape(rows_per_iter, 1)

                    # rel-mean
                    rel_m_center_f = (m_center_oth_f - y_rep).reshape(rows_per_iter, d-1)
                    rel_y_m_out_f  = (m_out_f - y_rep)

                    # info features
                    inv_v_oth = 1.0 / torch.clamp(v_oth_f, min=EPS_V)
                    x_m_div_v_f = m_center_oth_f * inv_v_oth
                    x_logv_f    = torch.log(torch.clamp(v_oth_f, min=EPS_V))
                    x_inv_v_f   = inv_v_oth
                    H_reshpin_f = h_oth_f

                    y_div_sigma2_f = (y_rep * inv_sig)
                    log_sigma2_f   = torch.full((rows_per_iter, 1), log_sig, device=DEVICE, dtype=DTYPE)
                    inv_sigma2_f   = torch.full((rows_per_iter, 1), inv_sig, device=DEVICE, dtype=DTYPE)

                    y_out_m_f    = m_out_f
                    y_out_logv_f = torch.log(torch.clamp(v_raw_f, min=EPS_V))
                    y_out_inv_v_f= 1.0 / torch.clamp(v_raw_f, min=EPS_V)

                    # ---- write to HDF5 ----
                    sl = slice(global_ptr, global_ptr + rows_per_iter)

                    f["lvl_id"][sl] = lvl
                    f["b_id"][sl]   = bi
                    f["it_id"][sl]  = it

                    # legacy
                    f["leg_m_center"][sl, :] = m_center_oth_f.cpu().numpy()
                    f["leg_v"][sl, :]        = v_oth_f.cpu().numpy()
                    f["leg_h"][sl, :]        = h_oth_f.cpu().numpy()
                    f["leg_y"][sl, :]        = y_rep.cpu().numpy()
                    f["leg_sigma2"][sl, :]   = sig_rep.cpu().numpy()
                    f["leg_y_m_out"][sl, :]      = m_out_f.cpu().numpy()
                    f["leg_y_v_out_raw"][sl, :]  = v_raw_f.cpu().numpy()
                    f["leg_y_v_out_clip"][sl, :] = v_clip_f.cpu().numpy()

                    # rel-mean
                    f["rel_m_center"][sl, :] = rel_m_center_f.cpu().numpy()
                    f["rel_y_m_out"][sl, :]  = rel_y_m_out_f.cpu().numpy()

                    # info
                    f["x_m_div_v"][sl, :] = x_m_div_v_f.cpu().numpy()
                    f["x_logv"][sl, :]    = x_logv_f.cpu().numpy()
                    f["x_inv_v"][sl, :]   = x_inv_v_f.cpu().numpy()
                    f["H_reshpin"][sl, :] = H_reshpin_f.cpu().numpy()

                    f["y_div_sigma2"][sl, :] = y_div_sigma2_f.cpu().numpy()
                    f["log_sigma2"][sl, :]   = log_sigma2_f.cpu().numpy()
                    f["inv_sigma2"][sl, :]   = inv_sigma2_f.cpu().numpy()

                    f["y_out_m"][sl, :]     = y_out_m_f.cpu().numpy()
                    f["y_out_logv"][sl, :]  = y_out_logv_f.cpu().numpy()
                    f["y_out_inv_v"][sl, :] = y_out_inv_v_f.cpu().numpy()

                    global_ptr += rows_per_iter

                # 每个 b 样本 flush 一次，防止崩了全丢
                f.flush()
                if (bi % 5) == 0:
                    print(f"  b={bi:03d}/{ROMDOM_B_TIMES} wrote rows={global_ptr}/{total_rows}")

    assert global_ptr == total_rows, f"write mismatch: global_ptr={global_ptr}, total_rows={total_rows}"
    f.close()

    end_time = datetime.now()
    print(f"\nSaved -> {OUT_H5}")
    print(f"end time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"elapsed: {end_time - start_time}")

if __name__ == "__main__":
    main()