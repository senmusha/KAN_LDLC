import numpy as np
import matplotlib.pyplot as plt

# 加载之前保存的数据
data = np.load('8_3_SER_data.npz')

vnr = data['vnr']
SER_LDLC = data['SER_LDLC']
SER_NET = data['SER_NET']

# 重新绘制图像
plt.semilogy(vnr, SER_LDLC, label='SER_LDLC')
plt.semilogy(vnr, SER_NET, label='8_3_kan')
plt.legend()
plt.xlabel('VNR')
plt.ylabel('SER')
plt.title('SER vs VNR')
plt.grid(True)
plt.show()