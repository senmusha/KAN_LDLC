import numpy as np
import matplotlib.pyplot as plt
import torch
import time
import scipy.io
from scipy.sparse import csr_matrix
import sys
from datetime import datetime
import joblib

scaler_X = joblib.load('scaler_X_100_3.pkl')
scaler_y = joblib.load('scaler_y_100_3.pkl')
sys.path.append(r"C:\Users\User\Desktop\kan\efficient-kan-master\src\efficient_kan")
from kan import KAN

start_time = datetime.now()
print(f"程序开始运行时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

# 加载 MATLAB 文件
mat_data = scipy.io.loadmat('ldlc_n100_d3_alpha0p667.mat')

# 从 mat_data 提取稀疏矩阵 S
H = mat_data['H']

# 将 MATLAB 稀疏矩阵转换为 SciPy 的 csr_matrix
S_sparse = csr_matrix(H)


model = torch.load('100_3_model.pth')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
def Fast_LDLC_decoder(y, H, iter_limit, n_sigma, b, model ):

    m, n = H.shape
    row, col = np.nonzero(H)
    q_m = np.zeros((m, n))
    q_net_m = np.zeros((m, n))
    q_v = np.zeros((m, n))
    q_net_v = np.zeros((m, n))
    r_m = np.zeros((m, n))
    r_net_m = np.zeros((m, n))
    r_v = np.zeros((m, n))
    r_net_v = np.zeros((m, n))

    for i in range(len(row)):
        q_m[row[i], col[i]] = y[col[i]]
        q_net_m[row[i], col[i]] = y[col[i]]
        q_v[row[i], col[i]] = n_sigma
        q_net_v[row[i], col[i]] = n_sigma

    for L in range(iter_limit):
        for j in range(m):
            row_index = np.nonzero(q_m[j, :])[0]
            for i in range(len(row_index)):
                r_m[j, row_index[i]] = -1 / H[j, row_index[i]] * (
                        np.dot(H[j, :], q_m[j, :]) - H[j, row_index[i]] * q_m[j, row_index[i]]
                )
                r_net_m[j, row_index[i]] = -1 / H[j, row_index[i]] * (
                        np.dot(H[j, :], (q_net_m)[j, :]) - H[j, row_index[i]] * q_net_m[j, row_index[i]]
                )
                r_v[j, row_index[i]] = 1 / (H[j, row_index[i]] ** 2) * (
                        np.dot(H[j, :] ** 2, q_v[j, :]) - H[j, row_index[i]] ** 2 * q_v[j, row_index[i]]
                )
                r_net_v[j, row_index[i]] = 1 / (H[j, row_index[i]] ** 2) * (
                        np.dot(H[j, :] ** 2, q_net_v[j, :]) - H[j, row_index[i]] ** 2 * q_net_v[j, row_index[i]]
                )

        for i in range(n):
            column_index = np.nonzero(r_m[:, i])[0]
            q_m_col, q_net_m_col, q_v_col, q_net_v_col = Fast_VariableNode(
                y[i], n_sigma, r_m[column_index, i], r_net_m[column_index, i], r_v[column_index, i],r_net_v[column_index, i], H[column_index, i],
                model
            )
            q_m[column_index, i] = q_m_col
            q_net_m[column_index, i] = q_net_m_col
            q_v[column_index, i] = q_v_col
            q_net_v[column_index, i] = q_net_v_col

    col_nzero_size = np.count_nonzero(q_m[:, 0])
    iter_mean = np.sum(q_m, axis=0) / col_nzero_size
    estimate_b = np.round(np.dot(H, iter_mean.T))
    iter_net_mean = np.sum(q_net_m, axis=0) / col_nzero_size
    estimate_net_b = np.round(np.dot(H, iter_net_mean.T))

    SER_1 = np.count_nonzero(estimate_b - b)
    SER_2 = np.count_nonzero(estimate_net_b - b)

    return SER_1, SER_2

def Fast_VariableNode(y, n_sigma, r_m, net_m, r_v, r_net_v, H, model):
    d = len(r_m)
    gauss_num = 3
    m_e = np.zeros((d, gauss_num))
    v_e = np.zeros((d, gauss_num))
    c_e = np.zeros((d, gauss_num))

    m_a_k = np.zeros((d, gauss_num**(d-1)))
    v_a = np.zeros((d, gauss_num**(d-1)))
    c_a_k = np.zeros((d, gauss_num**(d-1)))

    m_b_k = np.zeros((d, gauss_num**(d-1)))
    v_b = np.zeros((d, gauss_num**(d-1)))
    c_b_k = np.zeros((d, gauss_num**(d-1)))

    m_ab = np.zeros((d, gauss_num**(d-1)))
    v_ab = np.zeros((d, gauss_num**(d-1)))
    c_ab = np.zeros((d, gauss_num**(d-1)))

    m_e_final = np.zeros((d, gauss_num**(d-1)))
    v_e_final = np.zeros((d, gauss_num**(d-1)))
    c_e_final = np.zeros((d, gauss_num**(d-1)))

    c_e_normalize = np.zeros((d, gauss_num**(d-1)))

    m_e_out = np.zeros(d)
    v_e_out = np.zeros(d)
    v_final = np.zeros(d)

    m_e_net = np.zeros((d, 3))
    v_e_net = np.zeros((d, 3))
    c_e_net = np.zeros((d, 3))

    m_e_out = np.zeros(d)
    m_net_out = np.zeros(d)
    v_e_out = np.zeros(d)
    v_net_out = np.zeros(d)
    v_final = np.zeros(d)

    for e in range(d):
        b_e = np.round(H[e] * (y - net_m[e]))
        for i in range(gauss_num):
            m_e_net[e, i] = r_m[e] + (b_e + i - 1) / H[e]
            v_e_net[e, i] = r_v[e]
            c_e_net[e, i] = 1 / gauss_num
    m_e_net = m_e_net[:, 1].T
    #m_e_net = net_m
    start_time1 = time.time()
    for e in range(d):
        n_sigma_array = np.array([n_sigma])
        A = np.arange(0, d)
        index = np.setdiff1d(A, e) #-1
        #m_in = np.concatenate([m_e_net[index[0] - 1, :], m_e_net[index[1] - 1, :]])
        m_in = m_e_net[index]
        H_in = H[index]
        v_in = r_net_v[np.setdiff1d(A, e)]
        y_in = np.array([y])
        net_input_1 = np.concatenate([m_in, v_in,  y_in, n_sigma_array])#H_in,
        new_input_scaled = scaler_X.transform(net_input_1.reshape(1, -1))
        net_input_tensor = torch.tensor(new_input_scaled, dtype=torch.float32).unsqueeze(0)  # 添加批次维度

        # 检查模型的设备，假设模型已经移动到 GPU 上
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # 将 net_input_tensor 移动到相同的设备
        net_input_tensor = net_input_tensor.to(device)

        with torch.no_grad():
            '''
            output_original = scaler_y.inverse_transform(output_scaled_np)
            m_net_out[e], v_net_out[e] = output_original.flatten()
            output_scaled_np = output.cpu().numpy().squeeze()   # 转为 NumPy
            output_original = scaler_y.inverse_transform(output_scaled_np)
            v_net_out[e] = max(v_net_out[e], 0.001)
            '''
            output = model(net_input_tensor)
            output_scaled_np = output.cpu().numpy()  # 将输出从张量转换为 NumPy
            output_scaled_np = output_scaled_np.squeeze()  # 确保形状是二维或一维
            output_original = scaler_y.inverse_transform(output_scaled_np.reshape(1, -1))  # 保证二维输入
            m_net_out[e], v_net_out[e] = output_original.flatten()
            v_net_out[e] = max(v_net_out[e], 0.001)

    end_time1 = time.time()
    elapsed_time1 = end_time1 - start_time1

    start_time2 = time.time()

    for e in range(d):
        b_e = np.round(H[e] * (y - r_m[e]))
        for i in range(gauss_num):
            m_e[e, i] = r_m[e] + (b_e + i - 1) / H[e]
            v_e[e, i] = r_v[e]
            c_e[e, i] = 1 / gauss_num

    for i in range(gauss_num):
        m_a_k[0, i] = m_e[0, i]
        v_a[0, i] = v_e[0, i]
        c_a_k[0, i] = c_e[0, i]

    for e in range(1, d-1):
        for j in range(gauss_num**(e)):
            for i in range(gauss_num):
                m_a_k[e, gauss_num * j + i], v_a[e, gauss_num * j + i], c_a_k[e, gauss_num * j + i] = Three_GaussMult(m_a_k[e-1, j], v_a[e-1, j], c_a_k[e-1, j], m_e[e, i], v_e[e, i], c_e[e, i])

    for i in range(gauss_num):
        m_b_k[d-1, i] = m_e[d-1, i]
        v_b[d-1, i] = v_e[d-1, i]
        c_b_k[d-1, i] = c_e[d-1, i]

    for e in range(d-2, 0, -1):
        for j in range(gauss_num**(d-e-1)):
            for i in range(gauss_num):
                m_b_k[e, gauss_num * j + i], v_b[e, gauss_num * j + i], c_b_k[e, gauss_num * j + i] = Three_GaussMult(m_b_k[e+1, j], v_b[e+1, j], c_b_k[e+1, j], m_e[e, i], v_e[e, i], c_e[e, i])

    m_ab[0, :] = m_b_k[1, :]
    v_ab[0, :] = v_b[1, :]
    c_ab[0, :] = c_b_k[1, :]
    m_ab[d-1, :] = m_a_k[d-2, :]
    v_ab[d-1, :] = v_a[d-2, :]
    c_ab[d-1, :] = c_a_k[d-2, :]

    for e in range(1, d-1):
        for j in range(gauss_num**(e)):
            for k in range(gauss_num**(d-e-1)):
                m_ab[e, gauss_num**(d-e-1) * j + k], v_ab[e, gauss_num**(d-e-1) * j + k], c_ab[e, gauss_num**(d-e-1) * j + k] = Three_GaussMult(m_a_k[e-1, j], v_a[e-1, j], c_a_k[e-1, j], m_b_k[e+1, k], v_b[e+1, k], c_b_k[e+1, k])

    for e in range(d):
        for k in range(gauss_num**(d-1)):
            m_e_final[e, k], v_e_final[e, k], c_e_final[e, k] = Three_GaussMult(m_ab[e, k], v_ab[e, k], c_ab[e, k], y, n_sigma, 1)
        for k in range(gauss_num**(d-1)):
            c_e_normalize[e, k] = c_e_final[e, k] / np.sum(c_e_final[e, :])
        m_e_out[e] = np.dot(c_e_normalize[e, :], m_e_final[e, :])
        v_e_out[e] = np.dot(c_e_normalize[e, :], m_e_final[e, :]**2 + v_e_final[e, :]) - m_e_out[e]**2
        v_final[e] = max(v_e_out[e], 0.001)
    end_time2 = time.time()
    elapsed_time2 = end_time2 - start_time2
    return m_e_out, m_net_out, v_final, v_net_out

def Three_GaussMult(m_1, v_1, c_1, m_2, v_2, c_2):
    v = 1 / (1 / v_1 + 1 / v_2)
    m = v * (m_1 / v_1 + m_2 / v_2)
    c = (c_1 * c_2 / np.sqrt(2 * np.pi * (v_1 + v_2))) * np.exp(-((m_1 - m_2)**2) / (2 * (v_1 + v_2)))
    return m, v, c


code_length = 100
code_degree = 3
H =S_sparse.toarray()
random_b_times = 800
iter_limit = 10

V = abs(np.linalg.det(np.linalg.inv(H))) ** (1/code_length)
vnr = np.arange(0, 4, 0.5)#3
v_n = ((V / (2 * np.pi * np.exp(1))) * 10 ** (-vnr / 10))

SER_LDLC = np.zeros(len(v_n))
SER_NET = np.zeros(len(v_n))
#MSE_m_r = np.zeros(len(v_n))
for i in range(len(v_n)):
    SER_ldlc = 0
    SER_net = 0
    #SER_net = 0
    for j in range(random_b_times):

        b = np.random.randint(-2, 3, size=code_length)
        # MATLAB: nsigma = v_n(i)
        n_sigma = v_n[i]
        # MATLAB: Lattice_x = H\transpose(b)
        Lattice_x = np.linalg.solve(H, b.T)
        # MATLAB: y = Lattice_x + sqrt(nsigma)*randn(8,1)
        y = Lattice_x + np.sqrt(n_sigma) * np.random.randn(code_length)

        SER_1, SER_2 = Fast_LDLC_decoder(y, H, iter_limit, n_sigma, b, model)

        SER_ldlc += SER_1
        SER_net += SER_2

    SER_LDLC[i] = SER_ldlc / (random_b_times * code_length)
    SER_NET[i] = SER_net / (random_b_times * code_length)

plt.semilogy(vnr, SER_LDLC, label='SER_LDLC')
plt.semilogy(vnr, SER_NET, label='SER_100_3_kan')
plt.legend()
plt.xlabel('VNR')
plt.ylabel('SER')
plt.title('SER vs VNR')
plt.show()
np.savez('100_3_SER_normal.npz', vnr=vnr, SER_LDLC=SER_LDLC, SER_NET=SER_NET)

end_time = datetime.now()
print(f"程序结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")