import numpy as np
import matplotlib.pyplot as plt




#semilogy(vnr,SER_LDLC)

#semilogy(vnr,SER_NET)

def Fast_LDLC_decoder(y, H, iter_limit, n_sigma,  b):
    m, n = H.shape
    row, col = np.nonzero(H)

    q_m = np.zeros((m, n))
    q_v = np.zeros((m, n))
    r_m = np.zeros((m, n))
    r_v = np.zeros((m, n))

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
            column_index = np.nonzero(r_m[:, i])[0]
            q_m[column_index, i], q_v[column_index, i] = Fast_VariableNode(y[i], n_sigma, r_m[column_index, i],
                                                                      r_v[column_index, i], H[column_index, i])

    col_nzero_size = np.count_nonzero(q_m[:, 0])
    iter_mean = np.sum(q_m, axis=0) / col_nzero_size
    eatmate_b = np.round(np.dot(H, iter_mean.T)).astype(int)

    SER_final = np.count_nonzero(eatmate_b - b)

    return SER_final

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

    return m_e_out, v_final

def Three_GaussMult(m_1, v_1, c_1, m_2, v_2, c_2):
    v = 1 / (1 / v_1 + 1 / v_2)
    m = v * (m_1 / v_1 + m_2 / v_2)
    c = (c_1 * c_2 / np.sqrt(2 * np.pi * (v_1 + v_2))) * np.exp(-((m_1 - m_2)**2) / (2 * (v_1 + v_2)))
    return m, v, c

h = [[1, 0, 0, 0.5, 0, 0, -0.25, 0],
     [0.25, 1, 0, 0, 0, 0, 0, -0.5],
     [0, 0.5, 1, 0, 0, 0, 0, 0.25],
     [0, 0, 0.25, 1, 0, 0, -0.5, 0],
     [0.5, 0, 0, 0, 1, -0.25, 0, 0],
     [0, 0, 0.5, 0.25, 0, 1, 0, 0],
     [0, -0.25, 0, 0, 0.5, 0, 1, 0],
     [0, 0, 0, 0, -0.25, 0.5, 0, 1]
     ]
H = np.array(h)
romdom_b_times = 1000
iter_limit = 10


V = abs(np.linalg.det(np.linalg.inv(H))) ** (1/4)
vnr = np.arange(0, 5, 0.5)
v_n = ((V / (2 * np.pi * np.exp(1))) * 10 ** (-vnr / 10))


SER_LDLC = np.zeros(len(v_n))
SER_NET = np.zeros(len(v_n))
MSE_m_r = np.zeros(len(v_n))
for i in range(len(v_n)):
    SER_ldlc = 0
    #SER_net = 0
    for j in range(romdom_b_times):
        b = np.random.randint(-3, 4, size=8)
        # MATLAB: nsigma = v_n(i)
        n_sigma = v_n[i]
        # MATLAB: Lattice_x = H\transpose(b)
        Lattice_x = np.linalg.solve(H, b.T)
        # MATLAB: y = Lattice_x + sqrt(nsigma)*randn(8,1)
        y = Lattice_x + np.sqrt(n_sigma) * np.random.randn(8)

        SER_1 = Fast_LDLC_decoder(y, H, iter_limit, n_sigma,  b)

        SER_ldlc = SER_ldlc + SER_1
        #SER_net = SER_net + SER_2
    SER_LDLC[i]= SER_ldlc/(romdom_b_times*8)
    #SER_NET[i] = SER_net/(romdom_b_times*8)

plt.plot(vnr,SER_LDLC)
plt.yscale('log')
plt.show()