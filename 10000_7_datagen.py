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
MAT_PATH = "ldlc_n10000_d7_alpha0p857.mat"
MAT_KEY  = "H"

iter_limit = 10
romdom_b_times = 100         # 每个 nsigma 档生成多少个样本（旧代码同名变量）

batch_size = 16                # n=10000,d=7 建议 4~16；n=100,d=5 可 64~256
col_chunk  = 1024              # 分块处理列（n大时很重要）

gauss_num = 3
assert gauss_num == 3

# PCG for (H^T H) x = H^T b（edge-only）
cg_max_iter = 80
cg_tol = 1e-5
cg_check_every = 10

# 噪声档位（旧代码风格：按 v_n 顺序跑完）
vnr = np.arange(0, 4, 0.5).astype(np.float32)  # 8 levels
v_n = (10 ** (-vnr / 10)).astype(np.float32)   # 你要换成真实表就改这里

OUT_DIR = "./train_single_file"
os.makedirs(OUT_DIR, exist_ok=True)

SAVE_IDS = True  # 建议 True：保存 sample_id/sigma_id，方便后面按样本切 train/val

# ==========================================================
# Torch setup
# ==========================================================
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "没检测到 CUDA GPU，请先装带CUDA的PyTorch。"

start_time = datetime.now()
print(f"开始: {start_time.strftime('%Y-%m-%d %H:%M:%S')} | device={device}")

# ==========================================================
# Load sparse H (COO)（只加载H，避免mat重复变量警告）
# ==========================================================
mat = scipy.io.loadmat(MAT_PATH, variable_names=[MAT_KEY])
H = mat[MAT_KEY]
if sp.issparse(H):
    H = H.tocoo()
else:
    H = sp.coo_matrix(H)

m, n = H.shape
row = H.row.astype(np.int64)
col = H.col.astype(np.int64)
val = H.data.astype(np.float32)
E = len(val)

print(f"H: {m}x{n}, nnz={E}")

# ==========================================================
# Infer column degree d（要求每列度相同）
# ==========================================================
col_deg = np.bincount(col, minlength=n)
d = int(col_deg.max())
if not np.all(col_deg == d):
    raise ValueError(f"列度不规则：min={col_deg.min()}, max={col_deg.max()}。当前实现按规则度矩阵写的。")

K = 3 ** (d - 1)
print(f"Inferred column degree d = {d} => K=3^(d-1)={K}")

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
edge_row = torch.tensor(row, device=device, dtype=torch.long)          # [E] in [0,m)
edge_col = torch.tensor(col, device=device, dtype=torch.long)          # [E] in [0,n)
edge_h   = torch.tensor(val, device=device, dtype=torch.float32)       # [E]

col_edge_ids = torch.tensor(edge_by_col, device=device, dtype=torch.long)  # [n,d]
h_col_t      = torch.tensor(h_by_col, device=device, dtype=torch.float32)  # [n,d]

# comb indices: [K, d-1], entries in {0,1,2}
def build_comb_indices(d_minus_1: int):
    grids = [torch.arange(3, device=device) for _ in range(d_minus_1)]
    return torch.cartesian_prod(*grids)

comb = build_comb_indices(d - 1)  # [K, d-1]
offsets = torch.tensor([-1.0, 0.0, 1.0], device=device, dtype=torch.float32)

_TWO_PI = 2.0 * math.pi
def gauss_mult(m1, v1, c1, m2, v2, c2):
    v = 1.0 / (1.0 / v1 + 1.0 / v2)
    m_ = v * (m1 / v1 + m2 / v2)
    c = (c1 * c2 / torch.sqrt((_TWO_PI) * (v1 + v2))) * torch.exp(-((m1 - m2) ** 2) / (2.0 * (v1 + v2)))
    return m_, v, c

# ==========================================================
# Sparse matvec on GPU using only edges
# H: m x n
# ==========================================================
@torch.no_grad()
def spmv_H(x):  # x: [B,n] -> [B,m]
    B = x.shape[0]
    out = torch.zeros((B, m), device=device, dtype=torch.float32)
    x_on_edges = x.gather(1, edge_col.view(1, -1).expand(B, -1))  # [B,E]
    out.scatter_add_(1, edge_row.view(1, -1).expand(B, -1), edge_h.view(1, -1) * x_on_edges)
    return out

@torch.no_grad()
def spmv_HT(u):  # u: [B,m] -> [B,n]
    B = u.shape[0]
    out = torch.zeros((B, n), device=device, dtype=torch.float32)
    u_on_edges = u.gather(1, edge_row.view(1, -1).expand(B, -1))  # [B,E]
    out.scatter_add_(1, edge_col.view(1, -1).expand(B, -1), edge_h.view(1, -1) * u_on_edges)
    return out

@torch.no_grad()
def spmv_A(x):   # A = H^T H: [B,n] -> [B,n]
    return spmv_HT(spmv_H(x))

# Jacobi preconditioner diag(H^T H) = sum_col h^2
diag = torch.zeros((n,), device=device, dtype=torch.float32)
diag.scatter_add_(0, edge_col, edge_h * edge_h)
M_inv = 1.0 / torch.clamp(diag, min=1e-8)

@torch.no_grad()
def pcg_solve_normal_eq(b, max_iter=80, tol=1e-5, check_every=10):
    """
    Solve (H^T H) x = H^T b for x
    b: [B,m]
    """
    rhs = spmv_HT(b)              # [B,n]
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    z = r * M_inv.view(1, -1)
    p = z.clone()
    rz_old = (r * z).sum(dim=1, keepdim=True)
    rhs_norm = torch.norm(rhs, dim=1, keepdim=True).clamp_min(1e-12)

    for it in range(1, max_iter + 1):
        Ap = spmv_A(p)
        pAp = (p * Ap).sum(dim=1, keepdim=True).clamp_min(1e-20)
        alpha = rz_old / pAp

        x = x + alpha * p
        r = r - alpha * Ap

        if (it % check_every == 0) or (it == max_iter):
            rel = torch.norm(r, dim=1, keepdim=True) / rhs_norm
            if torch.all(rel < tol):
                break

        z = r * M_inv.view(1, -1)
        rz_new = (r * z).sum(dim=1, keepdim=True)
        beta = rz_new / rz_old.clamp_min(1e-20)
        p = z + beta * p
        rz_old = rz_new

    return x  # [B,n]

# ==========================================================
# Allocate ONE dataset (single file)
# rows = (num_levels * romdom_b_times) * iter_limit * n * d
# ==========================================================
num_levels = len(v_n)
total_samples = num_levels * romdom_b_times
rows_total = total_samples * iter_limit * n * d
print(f"total_samples = {total_samples} (levels={num_levels} * per_level={romdom_b_times})")
print(f"rows_total = {rows_total:,} (= samples * iter * n * d)")

tmp_dir = os.path.join(OUT_DIR, "tmp_build")
os.makedirs(tmp_dir, exist_ok=True)

mm_x1 = np.memmap(os.path.join(tmp_dir, "train_reshapdate_1.dat"),
                  dtype=np.float32, mode="w+", shape=(rows_total, d-1))
mm_x2 = np.memmap(os.path.join(tmp_dir, "train_reshapdate_2.dat"),
                  dtype=np.float32, mode="w+", shape=(rows_total, 3*(d-1)))
mm_xv = np.memmap(os.path.join(tmp_dir, "train_reshapdate_v.dat"),
                  dtype=np.float32, mode="w+", shape=(rows_total, d-1))
mm_yout = np.memmap(os.path.join(tmp_dir, "train_reshapoutdate.dat"),
                    dtype=np.float32, mode="w+", shape=(rows_total, 1))
mm_vout = np.memmap(os.path.join(tmp_dir, "train_reshapoutV.dat"),
                    dtype=np.float32, mode="w+", shape=(rows_total, 1))
mm_sig = np.memmap(os.path.join(tmp_dir, "train_sigma.dat"),
                   dtype=np.float32, mode="w+", shape=(rows_total, 1))
mm_yin = np.memmap(os.path.join(tmp_dir, "y_reshapin.dat"),
                   dtype=np.float32, mode="w+", shape=(rows_total, 1))
mm_hin = np.memmap(os.path.join(tmp_dir, "H_reshpin.dat"),
                   dtype=np.float32, mode="w+", shape=(rows_total, d-1))

if SAVE_IDS:
    mm_sample_id = np.memmap(os.path.join(tmp_dir, "sample_id.dat"),
                             dtype=np.int32, mode="w+", shape=(rows_total, 1))
    mm_sigma_id  = np.memmap(os.path.join(tmp_dir, "sigma_id.dat"),
                             dtype=np.int16, mode="w+", shape=(rows_total, 1))

# ==========================================================
# Main generation (按 level 顺序跑完，但写到同一套 memmap)
# ==========================================================
@torch.no_grad()
def run_all():
    ptr = 0
    edge_row_idx = edge_row.view(1, -1)
    edge_col_idx = edge_col.view(1, -1)

    global_sample_counter = 0  # 0..total_samples-1

    for lid, nsigma in enumerate(v_n):
        nsigma = float(nsigma)
        print(f"\n[Level {lid:02d}/{num_levels-1:02d}] nsigma={nsigma:.4e}")

        # 按 batch 生成 romdom_b_times 个样本
        for s in range(0, romdom_b_times, batch_size):
            B = min(batch_size, romdom_b_times - s)

            # sample ids for this mini-batch
            batch_sample_ids = np.arange(global_sample_counter, global_sample_counter + B, dtype=np.int32)
            global_sample_counter += B

            # --- b in Z^m, solve x in R^n ---
            b = torch.randint(-2, 3, (B, m), device=device, dtype=torch.int32).to(torch.float32)
            x = pcg_solve_normal_eq(b, max_iter=cg_max_iter, tol=cg_tol, check_every=cg_check_every)

            # y = x + noise
            y = x + math.sqrt(nsigma) * torch.randn((B, n), device=device, dtype=torch.float32)

            # init q on edges
            q_m = y.gather(1, edge_col_idx.expand(B, -1))                          # [B,E]
            q_v = torch.full((B, E), nsigma, device=device, dtype=torch.float32)   # [B,E]

            for it in range(iter_limit):
                # ===== CN update (scatter on rows) =====
                s_m = torch.zeros((B, m), device=device, dtype=torch.float32)
                s_v = torch.zeros((B, m), device=device, dtype=torch.float32)

                row_idx = edge_row_idx.expand(B, -1)
                s_m.scatter_add_(1, row_idx, edge_h.view(1, -1) * q_m)
                s_v.scatter_add_(1, row_idx, (edge_h.view(1, -1) ** 2) * q_v)

                s_m_e = s_m.gather(1, row_idx)
                s_v_e = s_v.gather(1, row_idx)

                r_m = -(s_m_e - edge_h.view(1, -1) * q_m) / edge_h.view(1, -1)  # [B,E]
                r_v =  (s_v_e - (edge_h.view(1, -1) ** 2) * q_v) / (edge_h.view(1, -1) ** 2)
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
                    v2_scalar = nsigma  # scalar

                    for t in range(d):
                        others = [i for i in range(d) if i != t]  # len=d-1
                        m_oth = m_e[:, :, others, :]   # [B,nb,d-1,3]
                        v_oth = v_e[:, :, others, :]   # [B,nb,d-1,3]

                        # --- universal gather (works for any d) ---
                        idx0 = comb[:, 0].view(1, 1, K).expand(B, nb, K)          # [B,nb,K]
                        m0 = m_oth[:, :, 0, :].unsqueeze(2).expand(B, nb, K, 3)   # [B,nb,K,3]
                        v0 = v_oth[:, :, 0, :].unsqueeze(2).expand(B, nb, K, 3)

                        m_prod = m0.gather(-1, idx0.unsqueeze(-1)).squeeze(-1)    # [B,nb,K]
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

                    # ===== write dataset rows =====
                    base = B * nb
                    y_flat = y_ch.reshape(base, 1).float().cpu().numpy()
                    sig_flat = (np.ones((base, 1), np.float32) * np.float32(nsigma))

                    m1_np = m_e_input_1.reshape(base, d).float().cpu().numpy()
                    m2_np = m_e_input_2.reshape(base, d*3).float().cpu().numpy()
                    rv_np = v_e_input_v.reshape(base, d).float().cpu().numpy()
                    q_np  = q_m_out.reshape(base, d).float().cpu().numpy()
                    v_np  = v_e_out.reshape(base, d).float().cpu().numpy()

                    h_np = h_col_t[c0:c1, :].detach().cpu().numpy().astype(np.float32)  # [nb,d]

                    # 每条“样本”在当前 chunk 里重复 nb 次（对应 n 的子块）
                    # sample_id / sigma_id 也要对齐 base = B*nb
                    if SAVE_IDS:
                        sid_flat = np.repeat(batch_sample_ids, nb).reshape(base, 1)  # [B*nb,1]
                        lid_flat = (np.ones((base,1), np.int16) * np.int16(lid))

                    for t in range(d):
                        others = [i for i in range(d) if i != t]
                        sl = slice(ptr, ptr + base)

                        mm_x1[sl, :] = m1_np[:, others]
                        idx2 = []
                        for e in others:
                            idx2.extend([3*e+0, 3*e+1, 3*e+2])
                        mm_x2[sl, :] = m2_np[:, idx2]
                        mm_xv[sl, :] = rv_np[:, others]

                        mm_yout[sl, 0] = q_np[:, t]
                        mm_vout[sl, 0] = v_np[:, t]

                        mm_sig[sl, :] = sig_flat
                        mm_yin[sl, :] = y_flat

                        h_other = h_np[:, others]  # [nb,d-1]
                        mm_hin[sl, :] = np.repeat(h_other, B, axis=0)

                        if SAVE_IDS:
                            mm_sample_id[sl, :] = sid_flat
                            mm_sigma_id[sl, :]  = lid_flat

                        ptr += base

            torch.cuda.synchronize()

    assert ptr == rows_total, f"ptr mismatch: {ptr} vs {rows_total}"

run_all()

# flush
for mm in [mm_x1, mm_x2, mm_xv, mm_yout, mm_vout, mm_sig, mm_yin, mm_hin]:
    mm.flush()
if SAVE_IDS:
    mm_sample_id.flush()
    mm_sigma_id.flush()

# pack single npz (uncompressed)
out_npz = os.path.join(OUT_DIR, f"train_n{n}_d{d}_ALL.npz")
save_dict = dict(
    train_reshapdate_1=np.asarray(mm_x1),
    train_reshapdate_2=np.asarray(mm_x2),
    train_reshapdate_v=np.asarray(mm_xv),
    train_reshapoutdate=np.asarray(mm_yout),
    train_sigma=np.asarray(mm_sig),
    y_reshapin=np.asarray(mm_yin),
    H_reshpin=np.asarray(mm_hin),
    train_reshapoutV=np.asarray(mm_vout),
)
if SAVE_IDS:
    save_dict["sample_id"] = np.asarray(mm_sample_id)
    save_dict["sigma_id"]  = np.asarray(mm_sigma_id)

np.savez(out_npz, **save_dict)
print(f"\nSaved single file: {out_npz}")

end_time = datetime.now()
print(f"结束: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"总耗时: {end_time - start_time}")
