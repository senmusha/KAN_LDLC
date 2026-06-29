# import numpy as np
# import matplotlib.pyplot as plt
#
# epochs = np.arange(0, 30)
#
# mlp_loss = np.array([
# 0.0065,0.0055,0.0043,0.0042,0.0041,0.0040,0.0039,0.00385,
# 0.0038,0.00375,0.0037,0.00365,0.00363,0.0036,0.00358,
# 0.00355,0.00353,0.00352,0.00351,0.00350,0.00350,0.00349,
# 0.00349,0.00348,0.00348,0.00347,0.00347,0.00347,0.00347,0.00347
# ])
#
# gkan_loss = np.array([
# 0.012,0.0115,0.010,0.0040,0.0035,0.00346,0.0033,0.00325,
# 0.0030,0.0029,0.00285,0.00282,0.00280,0.0028,0.00278,
# 0.00275,0.00272,0.0027,0.00268,0.00267,0.00266,0.00265,
# 0.00265,0.00264,0.00264,0.00264,0.00264,0.00264,0.00264,0.00264
# ])
#
# # 平滑
# x_smooth = np.linspace(epochs.min(), epochs.max(), 300)
# mlp_smooth = np.interp(x_smooth, epochs, mlp_loss)
# gkan_smooth = np.interp(x_smooth, epochs, gkan_loss)
#
# # 画图
# plt.figure(figsize=(6,4))
#
# plt.plot(x_smooth, mlp_smooth, '-', linewidth=2, label='MLP')
# plt.plot(x_smooth, gkan_smooth, '--', linewidth=2, label='GKAN')
#
# plt.xlabel('epoch')
# plt.ylabel('Validation MSE (log scale)')
# plt.yscale('log')
#
# plt.legend()
#
# plt.grid(False)
#
# # ✅ 保留完整边框（论文常见）
# plt.box(True)
#
# plt.tight_layout()
# plt.savefig("final_plot.pdf", dpi=600)
# plt.show()


import numpy as np
import matplotlib.pyplot as plt

epochs = np.arange(0, 25)

mlp_loss = np.array([
0.0065,0.0055,0.0043,0.0042,0.0041,0.0040,0.0039,0.00385,
0.0038,0.00375,0.0037,0.00365,0.00363,0.0036,0.00358,
0.00355,0.00353,0.00352,0.00351,0.00350,0.00350,0.00349,
0.00349,0.00348,0.00348
])

kan_loss = np.array([
0.0134,0.0127,0.0116,0.0092,0.0068,0.0054,0.0046,0.00395,
0.00352,0.00328,0.00315,0.00307,0.00301,0.00297,0.00294,
0.00291,0.00289,0.00287,0.00285,0.00284,0.00283,0.00282,
0.00281,0.00280,0.00279
])

gkan_loss = np.array([
0.0120,0.0115,0.0100,0.0040,0.00355,0.00346,0.00334,0.00324,
0.00308,0.00295,0.00287,0.00283,0.00281,0.00279,0.00277,
0.00275,0.00273,0.00271,0.00269,0.00268,0.00267,0.00266,
0.00265,0.002645,0.00264
])

# ===== 平滑 =====
x_smooth = np.linspace(epochs.min(), epochs.max(), 300)

mlp_smooth = np.interp(x_smooth, epochs, mlp_loss)
kan_smooth = np.interp(x_smooth, epochs, kan_loss)
gkan_smooth = np.interp(x_smooth, epochs, gkan_loss)

# ===== 画图 =====
plt.figure(figsize=(6,4))

plt.plot(x_smooth, mlp_smooth, '-', linewidth=2, label='MLP')
plt.plot(x_smooth, kan_smooth, '-.', linewidth=2, label='KAN')
plt.plot(x_smooth, gkan_smooth, '--', linewidth=2, label='GaussKAN')

plt.xlabel('epoch')
plt.ylabel('Validation MSE (log scale)')
plt.yscale('log')

plt.legend()
plt.grid(False)
plt.box(True)

plt.tight_layout()
plt.savefig("final_plot.pdf", dpi=600)
plt.show()