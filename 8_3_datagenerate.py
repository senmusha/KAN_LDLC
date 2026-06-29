import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from datetime import datetime

start_time = datetime.now()
print(f"start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

def Fast_LDLC_decoder(y, H, iter_limit, n_sigma, Lattice_x):
    m, n = H.shape
    row, col = np.nonzero(H)

    q_m = np.zeros((m, n))
    q_v = np.zeros((m, n))
    r_m = np.zeros((m, n))
    r_v = np.zeros((m, n))


    train_in_date_1 = np.zeros((iter_limit * n, 3))
    train_in_date_2 = np.zeros((iter_limit * n, 9))
    train_out_date = np.zeros((iter_limit * n, 3))
    train_out_V = np.zeros((iter_limit * n, 3))
    train_out_Lattice_x = np.zeros((iter_limit * n, 3))
    train_H_in = np.zeros((iter_limit * n, 3))
    train_in_v = np.zeros((iter_limit * n, 3))
    y_in = np.zeros((iter_limit * n, 1))
    n_sigma_in = np.ones((iter_limit * n, 1)) * n_sigma

    for i in range(len(row)):
        q_m[row[i], col[i]] = y[col[i]]
        q_v[row[i], col[i]] = n_sigma

    for L in range(iter_limit):
        for j in range(m):
            row_index = np.nonzero(q_m[j, :])[0]
            for i in range(len(row_index)):
                r_m[j, row_index[i]] = -1 / H[j, row_index[i]] * (
                            np.dot(H[j, :], q_m[j, :]) - H[j, row_index[i]] * q_m[j, row_index[i]])
                r_v[j, row_index[i]] = 1 / (H[j, row_index[i]] ** 2) * (
                            np.dot(H[j, :] ** 2, q_v[j, :]) - H[j, row_index[i]] ** 2 * q_v[j, row_index[i]])

        for i in range(n):
            y_in[(L * n) + i, 0] = y[i]
            train_out_Lattice_x[(L * n) + i, :] = Lattice_x[i]
            column_index = np.nonzero(r_m[:, i])[0]
            q_m[column_index, i], q_v[column_index, i], m_e_input_1, m_e_input_2, v_e_input_v, v_e_out = Fast_VariableNode(
                y[i], n_sigma, r_m[column_index, i], r_v[column_index, i], H[column_index, i])
            train_in_date_1[(L * n) + i, :] = m_e_input_1
            train_in_date_2[(L * n) + i, :] = m_e_input_2
            train_out_date[(L * n) + i, :] = q_m[column_index, i]
            train_out_V[(L * n) + i, :] = v_e_out
            train_in_v[(L * n) + i, :] = v_e_input_v
            train_H_in[(L * n) + i, :] = H[column_index, i]

    return train_in_date_1, train_in_date_2, train_out_date, y_in, train_H_in, train_in_v, n_sigma_in, train_out_V

def Fast_VariableNode(y, n_sigma, r_m, r_v, H):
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
    v_e_input_v = r_v

    for e in range(d):
        b_e = np.round(H[e] * (y - r_m[e]))
        for i in range(gauss_num):
            m_e[e, i] = r_m[e] + (b_e + i - 1) / H[e]
            v_e[e, i] = r_v[e]
            c_e[e, i] = 1 / gauss_num

    m_e_input_1 = m_e[:, 1].T
    m_e_input_2 = np.concatenate((m_e[0, :], m_e[1, :], m_e[2, :]))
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

    return m_e_out, v_final, m_e_input_1, m_e_input_2, v_e_input_v, v_e_out

def Three_GaussMult(m_1, v_1, c_1, m_2, v_2, c_2):
    v = 1 / (1 / v_1 + 1 / v_2)
    m = v * (m_1 / v_1 + m_2 / v_2)
    c = (c_1 * c_2 / np.sqrt(2 * np.pi * (v_1 + v_2))) * np.exp(-((m_1 - m_2)**2) / (2 * (v_1 + v_2)))
    return m, v, c
'''
h_index = 0.577350269189626
h = [[1, 0, 0, h_index, 0, 0, -h_index, 0],
     [h_index, 1, 0, 0, 0, 0, 0, -h_index],
     [0, h_index, 1, 0, 0, 0, 0, h_index],
     [0, 0, h_index, 1, 0, 0, -h_index, 0],
     [h_index, 0, 0, 0, 1, -h_index, 0, 0],
     [0, 0, h_index, h_index, 0, 1, 0, 0],
     [0, -h_index, 0, 0, h_index, 0, 1, 0],
     [0, 0, 0, 0, -h_index, h_index, 0, 1]
     ]
'''
h = [[1,    0,    0,    0.5,  0,    0,   -0.25, 0],
     [0.25, 1,    0,    0,    0,    0,    0,   -0.5],
     [0,    0.5,  1,    0,    0,    0,    0,    0.25],
     [0,    0,    0.25, 1,    0,    0,   -0.5,  0],
     [0.5,  0,    0,    0,    1,   -0.25, 0,    0],
     [0,    0,    0.5,  0.25, 0,    1,    0,    0],
     [0,   -0.25, 0,    0,    0.5,  0,    1,    0],
     [0,    0,    0,    0,   -0.25, 0.5,  0,    1]
     ]


H = np.array(h)
romdom_b_times = 5000
iter_limit = 10

train_indate_1 = []
train_indate_2 = []
train_indate_v = []
train_outdate = []
train_outV = []
train_indate_sigma = []
y_in_all = []
train_H_in = []

train_reshapdate_1 = []
train_reshapdate_2 = []
train_reshapdate_v = []
train_sigma = []
train_reshapoutdate = []
train_reshapoutV = []
y_reshapin = []
H_reshpin = []

V = abs(np.linalg.det(np.linalg.inv(H))) ** (1/4)
vnr = np.arange(0, 4.5, 0.5)
v_n = ((V / (2 * np.pi * np.exp(1))) * 10 ** (-vnr / 10))

for j in range(len(v_n)):
    train_indate1 = []
    train_indate2 = []
    train_indatev = []
    trainoutdate = []
    trainout_V = []
    train_indatesigma = []
    y_inall = []
    train_Hin = []

    for i in range(romdom_b_times):
        b = np.random.randint(-3, 4, size=8)
        nsigma = v_n[j]
        Lattice_x = np.linalg.solve(H, b.T)
        y = Lattice_x + np.sqrt(nsigma) * np.random.randn(8)

        train_in_date_1, train_in_date_2, train_out_date, y_in, train_H, train_in_v, n_sigma_in, train_out_V = \
            Fast_LDLC_decoder(y, H, iter_limit, nsigma, Lattice_x)

        train_indate1.append(train_in_date_1)
        train_indate2.append(train_in_date_2)
        train_indatev.append(train_in_v)
        trainoutdate.append(train_out_date)
        trainout_V.append(train_out_V)
        train_indatesigma.append(n_sigma_in)
        y_inall.append(y_in)
        train_Hin.append(train_H)

    train_indate_1.extend(train_indate1)
    train_indate_2.extend(train_indate2)
    train_indate_v.extend(train_indatev)
    train_indate_sigma.extend(train_indatesigma)
    train_outdate.extend(trainoutdate)
    train_outV.extend(trainout_V)
    y_in_all.extend(y_inall)
    train_H_in.extend(train_Hin)

train_indate_1 = np.vstack(train_indate_1)
train_indate_2 = np.vstack(train_indate_2)
train_indate_v = np.vstack(train_indate_v)
train_indate_sigma = np.vstack(train_indate_sigma)
train_outdate = np.vstack(train_outdate)
train_outV = np.vstack(train_outV)
y_in_all = np.vstack(y_in_all)
train_H_in = np.vstack(train_H_in)

C = list(combinations(range(3), 2))
A = list(range(3))
M = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])

for index in C:
    ThreeGauss_index = np.hstack((M[index[0], :], M[index[1], :]))
    train_reshapdate_1.append(train_indate_1[:, index])
    train_reshapdate_2.append(train_indate_2[:, ThreeGauss_index])
    train_reshapdate_v.append(train_indate_v[:, index])
    train_reshapoutdate.append(train_outdate[:, list(set(A) - set(index))])
    train_reshapoutV.append(train_outV[:, list(set(A) - set(index))])
    train_sigma.append(train_indate_sigma)
    y_reshapin.append(y_in_all)
    H_reshpin.append(train_H_in[:, index])

train_reshapdate_1 = np.vstack(train_reshapdate_1)
train_reshapdate_2 = np.vstack(train_reshapdate_2)
train_reshapdate_v = np.vstack(train_reshapdate_v)
train_reshapoutdate = np.vstack(train_reshapoutdate)
train_reshapoutV = np.vstack(train_reshapoutV)
train_sigma = np.vstack(train_sigma)
y_reshapin = np.vstack(y_reshapin)
H_reshpin = np.vstack(H_reshpin)

end_time = datetime.now()
print(f"end time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")

#np.savez('83_fullconnect_traindata.npz', train_reshapdate_1=train_indate_1, train_reshapdate_2=train_reshapdate_2, train_reshapdate_v=train_indate_v,
#         train_reshapoutdate=train_outdate, train_sigma=train_indate_sigma, y_reshapin=y_in_all, H_reshpin=H_reshpin, train_reshapoutV=train_outV)

np.savez('8_3_train_data.npz', train_reshapdate_1=train_reshapdate_1, train_reshapdate_2=train_reshapdate_2, train_reshapdate_v=train_reshapdate_v,
         train_reshapoutdate=train_reshapoutdate, train_sigma=train_sigma, y_reshapin=y_reshapin, H_reshpin=H_reshpin, train_reshapoutV=train_reshapoutV)



