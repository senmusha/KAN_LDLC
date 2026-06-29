import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
'''
epochs = range(1, 11)
kan_loss = [0.00811, 0.00793, 0.00772, 0.00756, 0.00731, 0.00711, 0.00694, 0.00676, 0.00664, 0.00653]
dnn_loss = [0.01112, 0.00871, 0.00813, 0.00773, 0.00761, 0.00746, 0.00735, 0.00731, 0.00728, 0.00723]

plt.figure(figsize=(6,4))
plt.plot(epochs, kan_loss, label="KAN Training Loss")
plt.plot(epochs, dnn_loss, label="DNN Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("DNN vs KAN Training Loss for 6 Gaussian Multiplication")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt

# 假设你有两组训练损失数据：kan_loss 和 dnn_loss
# 并且它们的横坐标都是 epoch (从 1 到 10)
epochs = range(1, 11)

# 示例数据（可自行替换为实际数据）
kan_loss = [0.00811, 0.00793, 0.00772, 0.00756, 0.00731, 0.00711, 0.00694, 0.00676, 0.00664, 0.00653]
dnn_loss = [0.01112, 0.00871, 0.00813, 0.00773, 0.00761, 0.00746, 0.00735, 0.00731, 0.00728, 0.00723]

# ---------------------------
# 第一个图：KAN Training
# ---------------------------
plt.figure(figsize=(6,4))
plt.plot(epochs, kan_loss, label="Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("KAN Training For 6 Gaussian Multiplication")
plt.legend()
plt.grid(True)
plt.tight_layout()

# 如果想将图保存到本地，可以使用：
# plt.savefig("KAN_Training_Loss.png", dpi=300)

plt.show()

# ---------------------------
# 第二个图：DNN Training
# ---------------------------
plt.figure(figsize=(6,4))
plt.plot(epochs, dnn_loss, label="Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("DNN Training For 6 Gaussian Multiplication")
plt.legend()
plt.grid(True)
plt.tight_layout()

# 如果想将图保存到本地，可以使用：
# plt.savefig("DNN_Training_Loss.png", dpi=300)

plt.show()
'''
# 定义 x 轴范围
x = np.linspace(-10, 10, 1000)

# 定义 Channel PDF (高斯分布)
channel_mean = 0  # 高斯分布均值为 0
channel_pdf = np.exp(-(x ** 2) / (2 * 1.5 ** 2)) / (np.sqrt(2 * np.pi) * 1.5)

# 定义 Check Node Messages (周期性分布，带偏移)
def periodic_gaussian(x, period, amplitude=1.0, variance=1.0, offset=0, num_periods=5):
    periodic_signal = np.zeros_like(x)
    centers = []
    for n in range(-num_periods // 2, num_periods // 2 + 1):  # 调整周期范围
        center = n * period + offset
        centers.append(center)  # 保存每个高斯的中心位置
        periodic_signal += amplitude * np.exp(-((x - center) ** 2) / (2 * variance ** 2)) / (np.sqrt(2 * np.pi) * variance)
    return periodic_signal, centers

# 周期性 Check Node 消息，添加不同的偏移
check_node_1, centers_1 = periodic_gaussian(x, period=2.5, amplitude=1.0, variance=0.5, offset=1.5, num_periods=5)
check_node_2, centers_2 = periodic_gaussian(x, period=2.5, amplitude=1.0, variance=0.2, offset=1, num_periods=5)

# 选择横坐标离 channel_pdf 均值最近的三个高斯分布
def select_closest_gaussians(centers, num_select, mean):
    distances = np.abs(np.array(centers) - mean)  # 计算每个中心点到均值的距离
    closest_indices = np.argsort(distances)[:num_select]  # 获取距离最小的索引
    return [centers[i] for i in closest_indices]

selected_centers_1 = select_closest_gaussians(centers_1, 3, channel_mean)
selected_centers_2 = select_closest_gaussians(centers_2, 3, channel_mean)

# 绘制选中的高斯分布
def selected_gaussian_plot(x, centers, amplitude=1.0, variance=1.0):
    selected_signal = np.zeros_like(x)
    for center in centers:
        selected_signal += amplitude * np.exp(-((x - center) ** 2) / (2 * variance ** 2)) / (np.sqrt(2 * np.pi) * variance)
    return selected_signal

selected_check_node_1 = selected_gaussian_plot(x, selected_centers_1, amplitude=1.0, variance=0.5)
selected_check_node_2 = selected_gaussian_plot(x, selected_centers_2, amplitude=1.0, variance=0.2)

# 通过 moment matching 方法计算 final_variable_message 的高斯分布
def moment_matching_gaussian(x, pdf):
    pdf /= np.sum(pdf * (x[1] - x[0]))  # 归一化
    mean = np.sum(x * pdf * (x[1] - x[0]))  # 均值
    variance = np.sum(((x - mean) ** 2) * pdf * (x[1] - x[0]))  # 方差
    return mean, variance

# 计算 Final Variable Node Message 的 PDF
final_variable_pdf = channel_pdf * selected_check_node_1 * selected_check_node_2
mean, variance = moment_matching_gaussian(x, final_variable_pdf)

# 使用计算出的均值和方差生成近似高斯分布
final_variable_message = np.exp(-((x - mean) ** 2) / (2 * variance)) / (np.sqrt(2 * np.pi * variance))

# 创建绘图
plt.figure(figsize=(8, 10))

# 绘制选中的 Check Node Message #1
plt.subplot(4, 1, 1)
plt.plot(x, selected_check_node_1, color='blue')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 绘制选中的 Check Node Message #2
plt.subplot(4, 1, 2)
plt.plot(x, selected_check_node_2, color='blue')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 绘制 Channel PDF (红色曲线)
plt.subplot(4, 1, 3)
plt.plot(x, channel_pdf, color='red')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 绘制 Final Variable Node Message (Moment Matching)
plt.subplot(4, 1, 4)
plt.plot(x, final_variable_message, color='green')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 调整布局
plt.tight_layout()
plt.show()

'''
# 定义 x 轴范围
x = np.linspace(-10, 10, 1000)

# 定义 Channel PDF (高斯分布)
channel_mean = 0  # 高斯分布均值为 0
channel_pdf = np.exp(-(x ** 2) / (2 * 1.5 ** 2)) / (np.sqrt(2 * np.pi) * 1.5)

# 定义 Check Node Messages (周期性分布，带偏移)
def periodic_gaussian(x, period, amplitude=1.0, variance=1.0, offset=0, num_periods=5):
    # 生成有限周期性分布，添加偏移
    periodic_signal = np.zeros_like(x)
    centers = []
    for n in range(-num_periods // 2, num_periods // 2 + 1):  # 调整周期范围
        center = n * period + offset
        centers.append(center)  # 保存每个高斯的中心位置
        periodic_signal += amplitude * np.exp(-((x - center) ** 2) / (2 * variance ** 2)) / (np.sqrt(2 * np.pi) * variance)
    return periodic_signal, centers

# 周期性 Check Node 消息，添加不同的偏移
check_node_1, centers_1 = periodic_gaussian(x, period=2.5, amplitude=1.0, variance=0.5, offset=1.5, num_periods=5)  # 偏移量为 1.5
check_node_2, centers_2 = periodic_gaussian(x, period=2.5, amplitude=1.0, variance=0.2, offset=1, num_periods=5)    # 偏移量为 1

# 选择横坐标离 channel_pdf 均值最近的三个高斯分布
def select_closest_gaussians(centers, num_select, mean):
    distances = np.abs(np.array(centers) - mean)  # 计算每个中心点到均值的距离
    closest_indices = np.argsort(distances)[:num_select]  # 获取距离最小的索引
    return [centers[i] for i in closest_indices]

selected_centers_1 = select_closest_gaussians(centers_1, 3, channel_mean)
selected_centers_2 = select_closest_gaussians(centers_2, 3, channel_mean)

# 绘制选中的高斯分布
def selected_gaussian_plot(x, centers, amplitude=1.0, variance=1.0):
    selected_signal = np.zeros_like(x)
    for center in centers:
        selected_signal += amplitude * np.exp(-((x - center) ** 2) / (2 * variance ** 2)) / (np.sqrt(2 * np.pi) * variance)
    return selected_signal

selected_check_node_1 = selected_gaussian_plot(x, selected_centers_1, amplitude=1.0, variance=0.5)
selected_check_node_2 = selected_gaussian_plot(x, selected_centers_2, amplitude=1.0, variance=0.2)

# 计算最终 Variable Node Message (信号的乘积)
final_variable_message = channel_pdf * selected_check_node_1 * selected_check_node_2
final_variable_message /= np.max(final_variable_message)  # 归一化

# 创建绘图
plt.figure(figsize=(8, 10))

# 绘制选中的 Check Node Message #1
plt.subplot(4, 1, 1)
plt.plot(x, selected_check_node_1, color='blue')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 绘制选中的 Check Node Message #2
plt.subplot(4, 1, 2)
plt.plot(x, selected_check_node_2, color='blue')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 绘制 Channel PDF (红色曲线)
plt.subplot(4, 1, 3)
plt.plot(x, channel_pdf, color='red')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 绘制 Final Variable Node Message
plt.subplot(4, 1, 4)
plt.plot(x, final_variable_message, color='purple')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 调整布局
plt.tight_layout()
plt.show()


# 定义 x 轴范围
x = np.linspace(-10, 10, 1000)

# 定义 Channel PDF (高斯分布)
channel_pdf = np.exp(-(x ** 2) / (2 * 1.5 ** 2)) / (np.sqrt(2 * np.pi) * 1.5)

# 定义 Check Node Messages (周期性分布，带偏移)
def periodic_gaussian(x, period, amplitude=1.0, variance=1.0, offset=0, num_periods=5):
    # 生成有限周期性分布，添加偏移
    periodic_signal = np.zeros_like(x)
    for n in range(-num_periods // 2, num_periods // 2 + 1):  # 调整周期范围
        periodic_signal += amplitude * np.exp(-((x - n * period - offset) ** 2) / (2 * variance ** 2)) / (np.sqrt(2 * np.pi) * variance)
    return periodic_signal

# 周期性 Check Node 消息，添加不同的偏移
check_node_1 = periodic_gaussian(x, period=2.5, amplitude=1.0, variance=0.5, offset=1.5, num_periods=5)   # 无偏移
check_node_2 = periodic_gaussian(x, period=2.5, amplitude=1.0, variance=0.2, offset=1, num_periods=5)   # 偏移量为 1

# 计算最终 Variable Node Message (信号的乘积)
final_variable_message = channel_pdf * check_node_1 * check_node_2
final_variable_message /= np.max(final_variable_message)  # 归一化

# 创建绘图
plt.figure(figsize=(8, 10))

# 绘制 Check Node Messages
plt.subplot(4, 1, 1)
plt.plot(x, check_node_1, color='blue')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

plt.subplot(4, 1, 2)
plt.plot(x, check_node_2, color='blue')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 绘制 Channel PDF (红色曲线)
plt.subplot(4, 1, 3)
plt.plot(x, channel_pdf, color='red')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 绘制 Final Variable Node Message
plt.subplot(4, 1, 4)
plt.plot(x, final_variable_message, color='purple')
plt.legend(loc='upper right')
plt.axis('off')  # 隐藏坐标轴

# 调整布局
plt.tight_layout()
plt.show()



# 加载数据
data = np.load('8_3_SER_data.npz')#100_5_SER_data
#data = np.load('8_3_train_data.npz')

#features_1 = np.hstack((data['train_reshapdate_1'],  data['train_reshapdate_v'],  data['y_reshapin'], data['train_sigma']))
# 提取数据
vnr = data['vnr']
SER_LDLC = data['SER_LDLC']
SER_NET = data['SER_NET']

# 绘制图表
plt.semilogy(vnr, SER_LDLC, label='SER_LDLC')
plt.semilogy(vnr, SER_NET, label='SER_NET')
plt.legend()
plt.xlabel('VNR')
plt.ylabel('SER')
plt.title('SER vs VNR')
plt.show()
'''