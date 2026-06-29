import numpy as np
from datetime import datetime

# =========================================================
# Core math
# =========================================================
def Three_GaussMult(m_1, v_1, c_1, m_2, v_2, c_2):
    v = 1.0 / (1.0 / v_1 + 1.0 / v_2)
    m = v * (m_1 / v_1 + m_2 / v_2)
    c = (c_1 * c_2 / np.sqrt(2.0 * np.pi * (v_1 + v_2))) * np.exp(-((m_1 - m_2) ** 2) / (2.0 * (v_1 + v_2)))
    return m, v, c


def Fast_VariableNode(y, n_sigma, r_m, r_v, H, eps_v=1e-9):
    d = len(r_m)
    gauss_num = 3
    r_v = np.maximum(r_v, eps_v)

    m_e = np.zeros((d, gauss_num))
    v_e = np.zeros((d, gauss_num))
    c_e = np.zeros((d, gauss_num))

    K = gauss_num ** (d - 1)

    m_a_k = np.zeros((d, K))
    v_a   = np.zeros((d, K))
    c_a_k = np.zeros((d, K))

    m_b_k = np.zeros((d, K))
    v_b   = np.zeros((d, K))
    c_b_k = np.zeros((d, K))

    m_ab = np.zeros((d, K))
    v_ab = np.zeros((d, K))
    c_ab = np.zeros((d, K))

    m_e_final = np.zeros((d, K))
    v_e_final = np.zeros((d, K))
    c_e_final = np.zeros((d, K))

    c_e_normalize = np.zeros((d, K))

    m_e_out = np.zeros(d)
    v_e_out = np.zeros(d)
    v_final = np.zeros(d)

    v_e_input_v = r_v

    # 3-G per edge
    for e in range(d):
        b_e = np.round(H[e] * (y - r_m[e]))
        for i in range(gauss_num):
            m_e[e, i] = r_m[e] + (b_e + i - 1) / H[e]
            v_e[e, i] = r_v[e]
            c_e[e, i] = 1.0 / gauss_num

    m_e_input_1 = m_e[:, 1].T  # “中心”那一支
    # 旧字段保留（你现在不一定用）
    if d >= 3:
        m_e_input_2 = np.concatenate((m_e[0, :], m_e[1, :], m_e[2, :]))
    else:
        m_e_input_2 = m_e.reshape(-1)

    # forward combine
    for i in range(gauss_num):
        m_a_k[0, i] = m_e[0, i]
        v_a[0, i]   = v_e[0, i]
        c_a_k[0, i] = c_e[0, i]

    for e in range(1, d - 1):
        for j in range(gauss_num ** e):
            for i in range(gauss_num):
                idx = gauss_num * j + i
                m_a_k[e, idx], v_a[e, idx], c_a_k[e, idx] = Three_GaussMult(
                    m_a_k[e - 1, j], v_a[e - 1, j], c_a_k[e - 1, j],
                    m_e[e, i], v_e[e, i], c_e[e, i]
                )

    # backward combine
    for i in range(gauss_num):
        m_b_k[d - 1, i] = m_e[d - 1, i]
        v_b[d - 1, i]   = v_e[d - 1, i]
        c_b_k[d - 1, i] = c_e[d - 1, i]

    for e in range(d - 2, 0, -1):
        for j in range(gauss_num ** (d - e - 1)):
            for i in range(gauss_num):
                idx = gauss_num * j + i
                m_b_k[e, idx], v_b[e, idx], c_b_k[e, idx] = Three_GaussMult(
                    m_b_k[e + 1, j], v_b[e + 1, j], c_b_k[e + 1, j],
                    m_e[e, i], v_e[e, i], c_e[e, i]
                )

    # merge a/b
    m_ab[0, :]      = m_b_k[1, :]
    v_ab[0, :]      = v_b[1, :]
    c_ab[0, :]      = c_b_k[1, :]
    m_ab[d - 1, :]  = m_a_k[d - 2, :]
    v_ab[d - 1, :]  = v_a[d - 2, :]
    c_ab[d - 1, :]  = c_a_k[d - 2, :]

    for e in range(1, d - 1):
        leftN  = gauss_num ** e
        rightN = gauss_num ** (d - e - 1)
        for j in range(leftN):
            for k in range(rightN):
                idx = rightN * j + k
                m_ab[e, idx], v_ab[e, idx], c_ab[e, idx] = Three_GaussMult(
                    m_a_k[e - 1, j], v_a[e - 1, j], c_a_k[e - 1, j],
                    m_b_k[e + 1, k], v_b[e + 1, k], c_b_k[e + 1, k]
                )

    # multiply N(y, sigma2) + moment matching
    for e in range(d):
        for k in range(K):
            m_e_final[e, k], v_e_final[e, k], c_e_final[e, k] = Three_GaussMult(
                m_ab[e, k], v_ab[e, k], c_ab[e, k],
                y, max(n_sigma, eps_v), 1.0
            )
        s = np.sum(c_e_final[e, :])
        if s <= 0:
            c_e_normalize[e, :] = 1.0 / K
        else:
            c_e_normalize[e, :] = c_e_final[e, :] / s

        m_e_out[e] = np.dot(c_e_normalize[e, :], m_e_final[e, :])
        v_e_out[e] = np.dot(c_e_normalize[e, :], (m_e_final[e, :] ** 2 + v_e_final[e, :])) - m_e_out[e] ** 2
        v_final[e] = max(v_e_out[e], 0.001)

    return m_e_out, v_final, m_e_input_1, m_e_input_2, v_e_input_v, v_e_out


# =========================================================
# Decoder + data collection (BOTH domains)
# =========================================================
def Fast_LDLC_decoder_collect_both(y, H, iter_limit, n_sigma, eps_v=1e-9, eps_sig=1e-12):
    """
    生成 edge-level 样本：每行 = (iter, var i, target edge t)
    总行数 = iter_limit * n * d

    同时输出：
      - legacy/original 域
      - info/domain 域
    """
    m, n = H.shape
    row, col = np.nonzero(H)

    # infer d (regular)
    col_deg = np.count_nonzero(H, axis=0)
    d = int(col_deg.max())
    if not np.all(col_deg == d):
        raise ValueError(f"Column degree not regular: min={col_deg.min()}, max={col_deg.max()}")

    rows_total = iter_limit * n * d

    # --- legacy/original ---
    # 输入：m_center_others, v_others, h_others, y, sigma2
    leg_m_center = np.zeros((rows_total, d - 1), dtype=np.float64)
    leg_v        = np.zeros((rows_total, d - 1), dtype=np.float64)
    leg_h        = np.zeros((rows_total, d - 1), dtype=np.float64)
    leg_y        = np.zeros((rows_total, 1), dtype=np.float64)
    leg_sigma2   = np.zeros((rows_total, 1), dtype=np.float64)

    # 输出：m_out, v_out（给你两种：raw / clamped）
    leg_y_m_out      = np.zeros((rows_total, 1), dtype=np.float64)
    leg_y_v_out_raw  = np.zeros((rows_total, 1), dtype=np.float64)
    leg_y_v_out_clip = np.zeros((rows_total, 1), dtype=np.float64)

    # --- info/domain ---
    x_m_div_v = np.zeros((rows_total, d - 1), dtype=np.float64)
    x_logv    = np.zeros((rows_total, d - 1), dtype=np.float64)
    x_inv_v   = np.zeros((rows_total, d - 1), dtype=np.float64)
    H_reshpin = np.zeros((rows_total, d - 1), dtype=np.float64)

    y_div_sigma2 = np.zeros((rows_total, 1), dtype=np.float64)
    log_sigma2   = np.zeros((rows_total, 1), dtype=np.float64)
    inv_sigma2   = np.zeros((rows_total, 1), dtype=np.float64)

    y_out_m     = np.zeros((rows_total, 1), dtype=np.float64)
    y_out_logv  = np.zeros((rows_total, 1), dtype=np.float64)
    y_out_inv_v = np.zeros((rows_total, 1), dtype=np.float64)

    # messages
    q_m = np.zeros((m, n))
    q_v = np.zeros((m, n))
    r_m = np.zeros((m, n))
    r_v = np.zeros((m, n))

    for k in range(len(row)):
        q_m[row[k], col[k]] = y[col[k]]
        q_v[row[k], col[k]] = n_sigma

    inv_sig = 1.0 / max(n_sigma, eps_sig)
    log_sig = np.log(max(n_sigma, eps_sig))

    ptr = 0
    for _L in range(iter_limit):
        # CN update
        for j in range(m):
            row_index = np.nonzero(q_m[j, :])[0]
            for c in row_index:
                hjc = H[j, c]
                r_m[j, c] = -1.0 / hjc * (np.dot(H[j, :], q_m[j, :]) - hjc * q_m[j, c])
                r_v[j, c] =  1.0 / (hjc ** 2) * (np.dot(H[j, :] ** 2, q_v[j, :]) - (hjc ** 2) * q_v[j, c])

        # VN update per variable
        for i in range(n):
            column_index = np.nonzero(r_m[:, i])[0]  # size d
            rm_i = r_m[column_index, i]
            rv_i = np.maximum(r_v[column_index, i], eps_v)
            h_i  = H[column_index, i]

            m_out_vec, v_final_vec, m_center_vec, _m2_unused, v_in_vec, v_out_raw_vec = Fast_VariableNode(
                y[i], n_sigma, rm_i, rv_i, h_i, eps_v=eps_v
            )

            q_m[column_index, i] = m_out_vec
            q_v[column_index, i] = v_final_vec

            for t in range(d):
                oth = [k for k in range(d) if k != t]

                # ---------- legacy/original ----------
                v_oth = np.maximum(v_in_vec[oth], eps_v)

                leg_m_center[ptr, :] = m_center_vec[oth]
                leg_v[ptr, :]        = v_oth
                leg_h[ptr, :]        = h_i[oth]
                leg_y[ptr, 0]        = y[i]
                leg_sigma2[ptr, 0]   = n_sigma

                leg_y_m_out[ptr, 0]      = m_out_vec[t]
                leg_y_v_out_raw[ptr, 0]  = max(v_out_raw_vec[t], eps_v)
                leg_y_v_out_clip[ptr, 0] = max(v_final_vec[t], eps_v)  # 你的算法里 clamp 到 >=0.001

                # ---------- info/domain ----------
                inv_v_oth = 1.0 / v_oth
                x_m_div_v[ptr, :] = m_center_vec[oth] * inv_v_oth
                x_logv[ptr, :]    = np.log(v_oth)
                x_inv_v[ptr, :]   = inv_v_oth
                H_reshpin[ptr, :] = h_i[oth]

                y_div_sigma2[ptr, 0] = y[i] * inv_sig
                log_sigma2[ptr, 0]   = log_sig
                inv_sigma2[ptr, 0]   = inv_sig

                y_out_m[ptr, 0] = m_out_vec[t]
                vout = max(v_out_raw_vec[t], eps_v)
                y_out_logv[ptr, 0]  = np.log(vout)
                y_out_inv_v[ptr, 0] = 1.0 / vout

                ptr += 1

    assert ptr == rows_total
    return dict(
        # legacy/original
        leg_m_center=leg_m_center,
        leg_v=leg_v,
        leg_h=leg_h,
        leg_y=leg_y,
        leg_sigma2=leg_sigma2,
        leg_y_m_out=leg_y_m_out,
        leg_y_v_out_raw=leg_y_v_out_raw,
        leg_y_v_out_clip=leg_y_v_out_clip,

        # info/domain
        x_m_div_v=x_m_div_v,
        x_logv=x_logv,
        x_inv_v=x_inv_v,
        H_reshpin=H_reshpin,
        y_div_sigma2=y_div_sigma2,
        log_sigma2=log_sigma2,
        inv_sigma2=inv_sigma2,
        y_out_m=y_out_m,
        y_out_logv=y_out_logv,
        y_out_inv_v=y_out_inv_v,
        d=d
    )


# =========================================================
# Example main (toy 8x8)
# =========================================================
if __name__ == "__main__":
    start_time = datetime.now()
    print(f"start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    h = [[1,    0,    0,    0.5,  0,    0,   -0.25, 0],
         [0.25, 1,    0,    0,    0,    0,    0,   -0.5],
         [0,    0.5,  1,    0,    0,    0,    0,    0.25],
         [0,    0,    0.25, 1,    0,    0,   -0.5,  0],
         [0.5,  0,    0,    0,    1,   -0.25, 0,    0],
         [0,    0,    0.5,  0.25, 0,    1,    0,    0],
         [0,   -0.25, 0,    0,    0.5,  0,    1,    0],
         [0,    0,    0,    0,   -0.25, 0.5,  0,    1]]
    H = np.array(h, dtype=np.float64)
    n = H.shape[0]

    romdom_b_times = 100  # demo 小点；你自己改回 5000
    iter_limit = 10

    # toy VNR -> sigma2
    V = abs(np.linalg.det(np.linalg.inv(H))) ** (1 / 4)
    vnr = np.arange(0, 4.5, 0.5)
    v_n = ((V / (2 * np.pi * np.exp(1))) * 10 ** (-vnr / 10))

    # accumulate
    acc = None
    for nsigma in v_n:
        nsigma = float(nsigma)
        for _ in range(romdom_b_times):
            b = np.random.randint(-2, 3, size=n)
            x = np.linalg.solve(H, b.T)
            y = x + np.sqrt(nsigma) * np.random.randn(n)

            pack = Fast_LDLC_decoder_collect_both(y, H, iter_limit, nsigma)

            if acc is None:
                acc = {k: [v] for k, v in pack.items() if k != "d"}
                d = pack["d"]
            else:
                for k, v in pack.items():
                    if k == "d":
                        continue
                    acc[k].append(v)

    # stack + float32
    out = {}
    for k, lst in acc.items():
        out[k] = np.vstack(lst).astype(np.float32)

    # store d too
    out["d"] = np.int32(d)

    np.savez("train_data_both_domains.npz", **out)
    print("Saved -> train_data_both_domains.npz")

    end_time = datetime.now()
    print(f"end time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"elapsed: {end_time - start_time}")

    # quick shapes
    print("d =", d)
    for k in sorted(out.keys()):
        if k == "d":
            continue
        print(k, out[k].shape)
