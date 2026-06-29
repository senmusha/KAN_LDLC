#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GPU 加速版（precision/input-information-form 数据生成：减少 GPU->CPU 拷贝/同步 + 批量写 memmap）
核心改动：
  1) 每个 (iter, col_chunk) 只做一次 .cpu().numpy()（而不是每个 t 一次）
  2) 写 memmap 时按 “t-major block” 一次性写 base*d 行（ptr 一次加 base*d）
  3) 预计算 others 索引与 m2 的 3*(d-1) 索引，避免循环里重复构造
  4) 输入特征不再保存 raw mean/variance，而保存 precision/information form:
       eta = m / v, lambda = 1 / v
     同时保存 y_eta = y / sigma2, y_lambda = 1 / sigma2
  5) 输出标签同时保存 raw mean/variance 和 precision 标签 out_eta/out_lambda

注意：
- 仍然是 d=7, gauss_num=3 => K=3^(d-1)=729，VN 计算本身很重；
  这版主要把 I/O 与同步开销砍掉，通常能明显提速（尤其是磁盘写很大时）。
"""

import os
import math
import numpy as np
import scipy.io
import scipy.sparse as sp
from datetime import datetime
import torch

# ==========================================================
# Config（你主要改这里）
# ==========================================================
MAT_PATH = "ldlc_n1000_d7_alpha0p857.mat"
MAT_KEY  = "H"

iter_limit = 10
romdom_b_times = 200         # 每个 nsigma 档生成多少个样本

batch_size = 64               # 看显存
col_chunk  = 1024             # n=1000 时 1024 合理

gauss_num = 3
assert gauss_num == 3

# precision/input-information form 保存时用的方差下界。
# 如果 lambda=1/v 过大导致后续网络训练不稳，可以把 1e-6 改成 1e-3。
PREC_VAR_FLOOR = 1e-6
TARGET_VAR_FLOOR = 1e-6


vnr = np.linspace(0, 1.75, 5, dtype=np.float64)  # 5个噪声档位

OUT_DIR = "./train_single_file"
os.makedirs(OUT_DIR, exist_ok=True)

SAVE_IDS = True
CHECK_SOLVE_ONCE = True

# ==========================================================
# Torch setup
# ==========================================================
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "没检测到 CUDA GPU，请先装带 CUDA 的 PyTorch。"

start_time = datetime.now()
print(f"开始: {start_time.strftime('%Y-%m-%d %H:%M:%S')} | device={device}")

# ==========================================================
# Load H once
# ==========================================================
mat = scipy.io.loadmat(MAT_PATH, variable_names=[MAT_KEY])
H_raw = mat[MAT_KEY]
if sp.issparse(H_raw):
    H_sp = H_raw.tocoo()
else:
    H_sp = sp.coo_matrix(H_raw)

m, n = H_sp.shape
assert m == n, f"你说是方阵，但读到的是 {m}x{n}"
code_length = n

row = H_sp.row.astype(np.int64)
col = H_sp.col.astype(np.int64)
val = H_sp.data.astype(np.float32)
E = len(val)

print(f"H: {m}x{n}, nnz={E}")

# ==========================================================
# Compute V and v_n
# V = |det(inv(H))|^(2/n) = |det(H)|^(-2/n)   （你原代码风格）
# ==========================================================
H_dense_np = H_sp.toarray().astype(np.float64)  # n=1000 可行；n=10000 不可
sign, logabsdet = np.linalg.slogdet(H_dense_np) # log|det(H)|
V = np.exp(-(2.0 / code_length) * logabsdet)    # |det(H)|^{-2/n}

v_n = (V / (2.0 * np.pi * np.e)) * (10.0 ** (-vnr / 10.0))
v_n = v_n.astype(np.float32)

print(f"Computed V={V:.6e}, num_levels={len(v_n)}, v_n[0]={v_n[0]:.4e}")

# ==========================================================
# Infer column degree d（要求每列度相同）
# ==========================================================
col_deg = np.bincount(col, minlength=n)
d = int(col_deg.max())
if not np.all(col_deg == d):
    raise ValueError(f"列度不规则：min={col_deg.min()}, max={col_deg.max()}。当前实现按规则度矩阵写的。")

K_expected = 3 ** (d - 1)
print(f"Inferred column degree d = {d} => K=3^(d-1)={K_expected}")

# ==========================================================
# Build column-grouped edge list: col_edge_ids[n,d] sorted by row
# ==========================================================
edge_ids = np.arange(E, dtype=np.int64)
order_cr = np.lexsort((row, col))                # sort by col then row
edge_by_col = edge_ids[order_cr].reshape(n, d)   # [n,d]
h_by_col    = val[order_cr].reshape(n, d)        # [n,d]

# ==========================================================
# Move edge lists to GPU
# ==========================================================
edge_row = torch.tensor(row, device=device, dtype=torch.long)          # [E]
edge_col = torch.tensor(col, device=device, dtype=torch.long)          # [E]
edge_h   = torch.tensor(val, device=device, dtype=torch.float32)       # [E]

col_edge_ids = torch.tensor(edge_by_col, device=device, dtype=torch.long)  # [n,d]
h_col_t      = torch.tensor(h_by_col,    device=device, dtype=torch.float32)  # [n,d]

# ==========================================================
# Precompute comb indices: comb[K, d-1] entries in {0,1,2}
# ==========================================================
def build_comb_indices(d_minus_1: int):
    grids = [torch.arange(3, device=device) for _ in range(d_minus_1)]
    return torch.cartesian_prod(*grids)

comb = build_comb_indices(d - 1)  # [K, d-1]
K = int(comb.shape[0])
assert K == K_expected

offsets = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=torch.float32)

_TWO_PI = 2.0 * math.pi
@torch.no_grad()
def gauss_mult(m1, v1, c1, m2, v2, c2):
    # v = 1 / (1/v1 + 1/v2)
    v = 1.0 / (1.0 / v1 + 1.0 / v2)
    m_ = v * (m1 / v1 + m2 / v2)
    c = (c1 * c2 / torch.sqrt((_TWO_PI) * (v1 + v2))) * torch.exp(-((m1 - m2) ** 2) / (2.0 * (v1 + v2)))
    return m_, v, c

# ==========================================================
# Sparse matvec on GPU using only edges (for residual check)
# ==========================================================
@torch.no_grad()
def spmv_H(x):  # x: [B,n] -> [B,m]
    B = x.shape[0]
    out = torch.zeros((B, m), device=device, dtype=torch.float32)
    x_on_edges = x.gather(1, edge_col.view(1, -1).expand(B, -1))  # [B,E]
    out.scatter_add_(1, edge_row.view(1, -1).expand(B, -1), edge_h.view(1, -1) * x_on_edges)
    return out

# ==========================================================
# Exact solve Hx=b for n=1000 (LU once on GPU)
# ==========================================================
H_dense_t = torch.tensor(H_dense_np, device=device, dtype=torch.float64)  # [n,n]
try:
    LU, piv = torch.linalg.lu_factor(H_dense_t)  # factor once
    HAVE_LU = True
    print("Using torch.linalg.lu_factor + lu_solve for exact lattice solve.")
except Exception as e:
    HAVE_LU = False
    print("lu_factor not available, fallback to torch.linalg.solve each time.")
    print("Reason:", repr(e))

@torch.no_grad()
def solve_H_exact(b_float32):  # b: [B,n] float32 -> x: [B,n] float32
    b64 = b_float32.to(torch.float64)
    if HAVE_LU:
        x64 = torch.linalg.lu_solve(LU, piv, b64.T).T
    else:
        x64 = torch.linalg.solve(H_dense_t, b64.T).T
    return x64.to(torch.float32)

# ==========================================================
# Dataset memmap allocation
# rows_total = total_samples * iter_limit * n * d
# ==========================================================
num_levels = len(v_n)
total_samples = num_levels * romdom_b_times
rows_total = total_samples * iter_limit * n * d
print(f"total_samples = {total_samples} (levels={num_levels} * per_level={romdom_b_times})")
print(f"rows_total = {rows_total:,} (= samples * iter * n * d)")

tmp_dir = os.path.join(OUT_DIR, "tmp_build")
os.makedirs(tmp_dir, exist_ok=True)

# ==========================================================
# Precision-form input memmaps
#   train_eta_center : middle branch eta=m/v of other d-1 edges, shape [rows, d-1]
#   train_eta_3      : all 3 branches eta=m/v of other d-1 edges, shape [rows, 3*(d-1)]
#   train_lambda     : lambda=1/v of other d-1 edges, shape [rows, d-1]
#   y_eta_in         : y/sigma2, shape [rows,1]
#   y_lambda_in      : 1/sigma2, shape [rows,1]
#   H_reshpin        : h values of other d-1 edges, shape [rows,d-1]
#
# Target memmaps
#   train_out_m      : 3-Gaussian VN moment-matched output mean
#   train_out_v      : 3-Gaussian VN moment-matched output variance, floored for stability
#   train_out_eta    : train_out_m / train_out_v
#   train_out_lambda : 1 / train_out_v
# ==========================================================
mm_eta1 = np.memmap(os.path.join(tmp_dir, "train_eta_center.dat"),
                    dtype=np.float32, mode="w+", shape=(rows_total, d-1))
mm_eta3 = np.memmap(os.path.join(tmp_dir, "train_eta_3.dat"),
                    dtype=np.float32, mode="w+", shape=(rows_total, 3*(d-1)))
mm_lam = np.memmap(os.path.join(tmp_dir, "train_lambda.dat"),
                   dtype=np.float32, mode="w+", shape=(rows_total, d-1))

mm_yeta = np.memmap(os.path.join(tmp_dir, "y_eta_in.dat"),
                    dtype=np.float32, mode="w+", shape=(rows_total, 1))
mm_ylam = np.memmap(os.path.join(tmp_dir, "y_lambda_in.dat"),
                    dtype=np.float32, mode="w+", shape=(rows_total, 1))

mm_hin = np.memmap(os.path.join(tmp_dir, "H_reshpin.dat"),
                   dtype=np.float32, mode="w+", shape=(rows_total, d-1))

mm_yout = np.memmap(os.path.join(tmp_dir, "train_out_m.dat"),
                    dtype=np.float32, mode="w+", shape=(rows_total, 1))
mm_vout = np.memmap(os.path.join(tmp_dir, "train_out_v.dat"),
                    dtype=np.float32, mode="w+", shape=(rows_total, 1))
mm_out_eta = np.memmap(os.path.join(tmp_dir, "train_out_eta.dat"),
                       dtype=np.float32, mode="w+", shape=(rows_total, 1))
mm_out_lam = np.memmap(os.path.join(tmp_dir, "train_out_lambda.dat"),
                       dtype=np.float32, mode="w+", shape=(rows_total, 1))

# Optional raw sigma is still saved for debugging / grouping.
mm_sig = np.memmap(os.path.join(tmp_dir, "train_sigma.dat"),
                   dtype=np.float32, mode="w+", shape=(rows_total, 1))

if SAVE_IDS:
    mm_sample_id = np.memmap(os.path.join(tmp_dir, "sample_id.dat"),
                             dtype=np.int32, mode="w+", shape=(rows_total, 1))
    mm_sigma_id  = np.memmap(os.path.join(tmp_dir, "sigma_id.dat"),
                             dtype=np.int16, mode="w+", shape=(rows_total, 1))

# ==========================================================
# Precompute CPU-side indices to avoid per-loop overhead
# - others_idx[t] : length d-1
# - idx2[t]       : length 3*(d-1) mapping for m2 input
# ==========================================================
others_idx = []
idx2_list = []
for t in range(d):
    oth = [i for i in range(d) if i != t]
    others_idx.append(np.array(oth, dtype=np.int64))
    idx2 = []
    for e in oth:
        idx2.extend([3*e+0, 3*e+1, 3*e+2])
    idx2_list.append(np.array(idx2, dtype=np.int64))

# ==========================================================
# Main generation
# ==========================================================
@torch.no_grad()
def run_all():
    ptr = 0
    edge_col_idx = edge_col.view(1, -1)

    global_sample_counter = 0
    checked_solve = False

    for lid, nsigma in enumerate(v_n):
        nsigma = float(nsigma)
        print(f"\n[Level {lid:02d}/{num_levels-1:02d}] nsigma={nsigma:.4e}")

        for s in range(0, romdom_b_times, batch_size):
            B = min(batch_size, romdom_b_times - s)

            batch_sample_ids = np.arange(global_sample_counter, global_sample_counter + B, dtype=np.int32)
            global_sample_counter += B

            # --- b in Z^n, exact solve Hx=b ---
            b = torch.randint(-2, 3, (B, n), device=device, dtype=torch.int32).to(torch.float32)
            x = solve_H_exact(b)  # [B,n] float32

            if CHECK_SOLVE_ONCE and (not checked_solve):
                res = spmv_H(x) - b
                rel = torch.norm(res, dim=1) / torch.norm(b, dim=1).clamp_min(1e-12)
                print(f"[Check solve] rel_res max={rel.max().item():.3e}, mean={rel.mean().item():.3e}")
                checked_solve = True

            # y = x + noise
            y = x + math.sqrt(nsigma) * torch.randn((B, n), device=device, dtype=torch.float32)

            # init q on edges
            q_m = y.gather(1, edge_col_idx.expand(B, -1))                          # [B,E]
            q_v = torch.full((B, E), nsigma, device=device, dtype=torch.float32)   # [B,E]

            for it in range(iter_limit):
                # ===== CN update =====
                s_m = torch.zeros((B, m), device=device, dtype=torch.float32)
                s_v = torch.zeros((B, m), device=device, dtype=torch.float32)

                row_idx = edge_row.view(1, -1).expand(B, -1)  # [B,E]
                eh = edge_h.view(1, -1)
                eh2 = (edge_h.view(1, -1) ** 2)

                s_m.scatter_add_(1, row_idx, eh * q_m)
                s_v.scatter_add_(1, row_idx, eh2 * q_v)

                s_m_e = s_m.gather(1, row_idx)
                s_v_e = s_v.gather(1, row_idx)

                r_m = -(s_m_e - eh * q_m) / eh
                r_v =  (s_v_e - eh2 * q_v) / eh2
                r_v = torch.clamp(r_v, min=1e-9)

                # ===== VN update (per column chunk) =====
                for c0 in range(0, n, col_chunk):
                    c1 = min(n, c0 + col_chunk)
                    nb = c1 - c0

                    eids = col_edge_ids[c0:c1, :]    # [nb,d]
                    eflat = eids.reshape(-1)         # [nb*d]

                    r_m_col = r_m.index_select(1, eflat).reshape(B, nb, d)
                    r_v_col = r_v.index_select(1, eflat).reshape(B, nb, d)
                    hcol    = h_col_t[c0:c1, :].unsqueeze(0)      # [1,nb,d]
                    ycol    = y[:, c0:c1].unsqueeze(-1)           # [B,nb,1]

                    # 3-Gauss components per edge
                    b_e = torch.round(hcol * (ycol - r_m_col))    # [B,nb,d]
                    m_e = r_m_col.unsqueeze(-1) + (b_e.unsqueeze(-1) + offsets.view(1,1,1,3)) / hcol.unsqueeze(-1)
                    v_e = r_v_col.unsqueeze(-1).expand_as(m_e)

                    # inputs to dataset
                    m_e_input_1 = m_e[..., 1]              # [B,nb,d]
                    m_e_input_2 = m_e.reshape(B, nb, d*3)  # [B,nb,3d]
                    v_e_input_v = r_v_col                  # [B,nb,d]

                    q_m_out = torch.empty((B, nb, d), device=device, dtype=torch.float32)
                    v_e_out = torch.empty((B, nb, d), device=device, dtype=torch.float32)

                    y_ch = y[:, c0:c1]  # [B,nb]
                    v2_scalar = nsigma

                    # ----- compute d outputs -----
                    for t in range(d):
                        others = [i for i in range(d) if i != t]  # len=d-1
                        m_oth = m_e[:, :, others, :]   # [B,nb,d-1,3]
                        v_oth = v_e[:, :, others, :]   # [B,nb,d-1,3]

                        # start with j=0
                        idx0 = comb[:, 0].view(1, 1, K).expand(B, nb, K)
                        m0 = m_oth[:, :, 0, :].unsqueeze(2).expand(B, nb, K, 3)
                        v0 = v_oth[:, :, 0, :].unsqueeze(2).expand(B, nb, K, 3)

                        m_prod = m0.gather(-1, idx0.unsqueeze(-1)).squeeze(-1)
                        v_prod = v0.gather(-1, idx0.unsqueeze(-1)).squeeze(-1)
                        c_prod = (1.0 / 3.0)

                        for j in range(1, d-1):
                            idxj = comb[:, j].view(1, 1, K).expand(B, nb, K)
                            mj_src = m_oth[:, :, j, :].unsqueeze(2).expand(B, nb, K, 3)
                            vj_src = v_oth[:, :, j, :].unsqueeze(2).expand(B, nb, K, 3)
                            mj = mj_src.gather(-1, idxj.unsqueeze(-1)).squeeze(-1)
                            vj = vj_src.gather(-1, idxj.unsqueeze(-1)).squeeze(-1)
                            m_prod, v_prod, c_prod = gauss_mult(m_prod, v_prod, c_prod, mj, vj, (1.0/3.0))

                        # multiply channel N(y, nsigma)
                        m2k = y_ch.unsqueeze(-1).expand(B, nb, K)
                        v2k = torch.full_like(m2k, v2_scalar)
                        m_fin, v_fin, c_fin = gauss_mult(m_prod, v_prod, c_prod, m2k, v2k, 1.0)

                        csum = torch.clamp(c_fin.sum(dim=-1, keepdim=True), min=1e-30)
                        w = c_fin / csum

                        mout = (w * m_fin).sum(dim=-1)  # [B,nb]
                        vout = (w * (m_fin**2 + v_fin)).sum(dim=-1) - mout**2
                        vout = torch.clamp(vout, min=0.0)

                        q_m_out[:, :, t] = mout
                        v_e_out[:, :, t] = vout

                    # update q on edges
                    q_v_new = torch.clamp(v_e_out, min=1e-3)
                    q_m.index_copy_(1, eflat, q_m_out.reshape(B, -1))
                    q_v.index_copy_(1, eflat, q_v_new.reshape(B, -1))

                    # ===== batch write dataset rows (ONE transfer + ONE write per chunk) =====
                    base = B * nb

                    # ---- ONE GPU->CPU transfer per tensor group ----
                    y_flat = y_ch.reshape(base, 1).contiguous()
                    m1_t = m_e_input_1.reshape(base, d).contiguous()
                    m2_t = m_e_input_2.reshape(base, 3*d).contiguous()
                    rv_t = v_e_input_v.reshape(base, d).contiguous()
                    q_t  = q_m_out.reshape(base, d).contiguous()
                    v_t  = v_e_out.reshape(base, d).contiguous()

                    # h is constant for this chunk (nb,d)
                    h_np_col = h_col_t[c0:c1, :].detach().cpu().numpy().astype(np.float32)  # [nb,d]

                    # synchronize once before pulling to cpu (avoid many implicit syncs)
                    torch.cuda.synchronize()

                    y_np  = y_flat.detach().cpu().numpy().astype(np.float32)   # [base,1]
                    m1_np = m1_t.detach().cpu().numpy().astype(np.float32)     # [base,d], middle branch means
                    m2_np = m2_t.detach().cpu().numpy().astype(np.float32)     # [base,3d], all branch means
                    rv_np = rv_t.detach().cpu().numpy().astype(np.float32)     # [base,d], edge variances
                    q_np  = q_t.detach().cpu().numpy().astype(np.float32)      # [base,d], output means
                    v_np  = v_t.detach().cpu().numpy().astype(np.float32)      # [base,d], output variances

                    # ---- convert input to precision / information form on CPU ----
                    # lambda_e = 1 / v_e
                    lam_np = 1.0 / np.maximum(rv_np, np.float32(PREC_VAR_FLOOR))          # [base,d]
                    eta1_np = m1_np * lam_np                                             # [base,d]

                    # m2 order is [edge0_comp0, edge0_comp1, edge0_comp2, edge1_comp0, ...].
                    # Each edge's 3 branch means share the same variance.
                    lam3_np = np.repeat(lam_np, 3, axis=1)                                # [base,3d]
                    eta3_np = m2_np * lam3_np                                             # [base,3d]

                    # Output labels: keep mean/variance and also save precision targets.
                    v_np_floor = np.maximum(v_np, np.float32(TARGET_VAR_FLOOR))            # [base,d]
                    out_lam_np = 1.0 / v_np_floor
                    out_eta_np = q_np * out_lam_np

                    # y channel precision.
                    y_lambda_scalar = np.float32(1.0 / max(nsigma, PREC_VAR_FLOOR))
                    y_eta_np = y_np * y_lambda_scalar                                     # [base,1]

                    # ---- build t-major blocks on CPU, then ONE memmap write of size base*d ----
                    big = base * d
                    sl_big = slice(ptr, ptr + big)

                    # output labels: t-major blocks => (d,base) then flatten
                    yout_big = q_np.T.reshape(big, 1)
                    vout_big = v_np_floor.T.reshape(big, 1)
                    out_eta_big = out_eta_np.T.reshape(big, 1)
                    out_lam_big = out_lam_np.T.reshape(big, 1)

                    # sigma / y precision: repeat per t as blocks
                    sig_big = (np.ones((big, 1), np.float32) * np.float32(nsigma))
                    yeta_big = np.tile(y_eta_np, (d, 1))
                    ylam_big = (np.ones((big, 1), np.float32) * y_lambda_scalar)

                    # precision input and h: allocate and fill per t (d is small, CPU loop OK)
                    eta1_big = np.empty((big, d-1), dtype=np.float32)
                    eta3_big = np.empty((big, 3*(d-1)), dtype=np.float32)
                    lam_big = np.empty((big, d-1), dtype=np.float32)
                    hin_big = np.empty((big, d-1), dtype=np.float32)

                    for t in range(d):
                        seg = slice(t*base, (t+1)*base)
                        oth = others_idx[t]
                        eta1_big[seg, :] = eta1_np[:, oth]               # [base,d-1]
                        lam_big[seg, :] = lam_np[:, oth]                 # [base,d-1]
                        eta3_big[seg, :] = eta3_np[:, idx2_list[t]]      # [base,3*(d-1)]

                        # h_other: [nb,d-1] repeat over B to align base
                        h_other = h_np_col[:, oth]                       # [nb,d-1]
                        hin_big[seg, :] = np.repeat(h_other, B, axis=0)

                    # write once
                    mm_eta1[sl_big, :] = eta1_big
                    mm_eta3[sl_big, :] = eta3_big
                    mm_lam[sl_big, :] = lam_big
                    mm_yout[sl_big, :] = yout_big
                    mm_vout[sl_big, :] = vout_big
                    mm_out_eta[sl_big, :] = out_eta_big
                    mm_out_lam[sl_big, :] = out_lam_big
                    mm_sig[sl_big, :] = sig_big
                    mm_yeta[sl_big, :] = yeta_big
                    mm_ylam[sl_big, :] = ylam_big
                    mm_hin[sl_big, :] = hin_big

                    if SAVE_IDS:
                        sid_flat = np.repeat(batch_sample_ids, nb).reshape(base, 1)  # [base,1]
                        sid_big = np.tile(sid_flat, (d, 1))                          # [base*d,1]
                        lid_big = (np.ones((big, 1), np.int16) * np.int16(lid))     # [base*d,1]
                        mm_sample_id[sl_big, :] = sid_big
                        mm_sigma_id[sl_big, :]  = lid_big

                    ptr += big

    assert ptr == rows_total, f"ptr mismatch: {ptr} vs {rows_total}"

run_all()

# flush
for mm in [mm_eta1, mm_eta3, mm_lam, mm_yout, mm_vout, mm_out_eta, mm_out_lam, mm_sig, mm_yeta, mm_ylam, mm_hin]:
    mm.flush()
if SAVE_IDS:
    mm_sample_id.flush()
    mm_sigma_id.flush()

# pack single npz (uncompressed)
out_npz = os.path.join(OUT_DIR, f"train_n{n}_d{d}_precision_ALL.npz")
save_dict = dict(
    # precision / information form inputs
    train_eta_center=np.asarray(mm_eta1),      # [rows, d-1], center branch eta=m/v
    train_eta_3=np.asarray(mm_eta3),           # [rows, 3*(d-1)], all three branch eta=m/v
    train_lambda=np.asarray(mm_lam),           # [rows, d-1], lambda=1/v
    y_eta_in=np.asarray(mm_yeta),              # [rows, 1], y/sigma2
    y_lambda_in=np.asarray(mm_ylam),           # [rows, 1], 1/sigma2
    H_reshpin=np.asarray(mm_hin),              # [rows, d-1], h values

    # targets, both raw and precision form
    train_out_m=np.asarray(mm_yout),           # [rows, 1], output mean
    train_out_v=np.asarray(mm_vout),           # [rows, 1], output variance after floor
    train_out_eta=np.asarray(mm_out_eta),      # [rows, 1], output eta=m/v
    train_out_lambda=np.asarray(mm_out_lam),   # [rows, 1], output lambda=1/v

    # debug / grouping
    train_sigma=np.asarray(mm_sig),            # [rows, 1], raw sigma2
)
if SAVE_IDS:
    save_dict["sample_id"] = np.asarray(mm_sample_id)
    save_dict["sigma_id"]  = np.asarray(mm_sigma_id)

np.savez(out_npz, **save_dict)
print("\nSaved precision-form single file:", out_npz)
print("Keys: train_eta_center, train_eta_3, train_lambda, y_eta_in, y_lambda_in, H_reshpin,")
print("      train_out_m, train_out_v, train_out_eta, train_out_lambda, train_sigma")

end_time = datetime.now()
print(f"结束: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"总耗时: {end_time - start_time}")
