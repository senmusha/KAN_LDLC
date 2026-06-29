import sys
from sklearn.decomposition import PCA
#sys.path.append(r"C:\Users\User\Desktop\kan\efficient-kan-master\src")
#from efficient_kan import KAN
sys.path.append(r"J:\program\kan\efficient-kan-master\src\efficient_kan")
from kan import KAN
import numpy as np
from sklearn.model_selection import train_test_split
# Train on MNIST
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
from datetime import datetime

# 记录并打印开始时间
start_time = datetime.now()
print(f"程序开始运行时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

data = np.load('100_5_data.npz')

def interleave_columns(mat1, mat2):
    # 确保行数相同
    assert mat1.shape == mat2.shape, "两个矩阵必须具有相同的形状"

    # 初始化一个空列表，用于存储交叉拼接的列
    interleaved = []

    # 交替添加列
    for i in range(mat1.shape[1]):
        interleaved.append(mat1[:, i])  # 添加mat1的第i列
        interleaved.append(mat2[:, i])  # 添加mat2的第i列

    # 将所有列堆叠成一个新的矩阵
    return np.column_stack(interleaved)


# 使用函数进行交叉拼接
#features_interleaved = interleave_columns(data['train_reshapdate_1'], data['train_reshapdate_v'])
#features_1 = np.hstack((features_interleaved, data['y_reshapin'], data['train_sigma']))
#features = []
#targets = []


features_1 = np.hstack((data['train_reshapdate_1'], data['train_reshapdate_v'],
data['y_reshapin'], data['train_sigma']))  # '''data['H_reshpin']'''',

features_2 = np.hstack((data['train_reshapdate_2'],  data['train_reshapdate_v'], data['y_reshapin'], data['train_sigma']))

targets_LDLC = np.hstack((data['train_reshapoutdate'], data['train_reshapoutV']))#

train_size = 0.8
test_size = 1 - train_size  # 自动计算测试集比例

# 使用 train_test_split 函数分割数据集
X_train, X_test, y_train, y_test = train_test_split(features_1, targets_LDLC, test_size=test_size, random_state=42)
'''
scaler_X = StandardScaler()
scaler_y = StandardScaler()

# 拟合并转换训练数据
X_train = scaler_X.fit_transform(X_train)
y_train = scaler_y.fit_transform(y_train)

pca = PCA(n_components=10)  # 指定 n_components=2，表示降维到 2 维
X_train = pca.fit_transform(X_train)

# 仅转换测试数据
X_test = scaler_X.transform(X_test)
X_test = pca.transform(X_test)
y_test = scaler_y.transform(y_test)
'''

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)
# 创建 TensorDataset
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

trainloader = DataLoader(train_dataset, batch_size=512, shuffle=True)
valloader = DataLoader(test_dataset, batch_size=512, shuffle=False)


# Define model
model = KAN([10, 64, 64, 64, 2])  # 10-inputsize
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
# Define optimizer
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
#optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# Define learning rate scheduler
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)

criterion = nn.MSELoss()

train_losses = []
for epoch in range(20):
    # Train
    model.train()
    with tqdm(trainloader) as pbar:
        for i, (X_train, y_train) in enumerate(pbar):
            inputs = X_train.to(device, dtype=torch.float)
            # outputs = y_train.to(device, dtype=torch.long)
            optimizer.zero_grad()
            real_output = model(inputs)
            loss = criterion(real_output, y_train.to(device))
            loss.backward()
            optimizer.step()
            # accuracy = (real_output.argmax(dim=1) == y_train.to(device)).float().mean()
            # pbar.set_postfix(loss=loss.item(), accuracy=accuracy.item(), lr=optimizer.param_groups[0]['lr'])

    # Validation
    model.eval()
    val_loss = 0
    val_accuracy = 0
    with torch.no_grad():
        for X_test, y_test in valloader:
            # images = images.view(-1, 28 * 28).to(device)
            inputs = X_test.to(device, dtype=torch.float)
            output = model(inputs)
            '''
            y_pred = output.cpu().numpy()
            y_pred_output = scaler_y.inverse_transform(y_pred)

            # 将测试集 y_test 反归一化，以便比较
            y_test = y_test.cpu().numpy()
            y_test_original = scaler_y.inverse_transform(y_test)

            y_pred_output_tensor = torch.tensor(y_pred_output, dtype=torch.float32)
            y_output_tensor = y_pred_output_tensor.to(device)  # 将数据移动到指定设备上，如 GPU

            # 将 NumPy 数组转换为 PyTorch 张量，并移动到指定设备上
            y_test_original = torch.tensor(y_test_original, dtype=torch.float32)
            y_test_original_tensor = y_test_original.to(device)

            val_loss += criterion(y_output_tensor, y_test_original_tensor.to(device)).item()
            '''
            val_loss += criterion(output, y_test.to(device)).item()


    val_loss /= len(valloader)
    train_losses.append(val_loss)
    # Update learning rate
    scheduler.step()

    print(
        f"Epoch {epoch + 1}, Val Loss: {val_loss}"  # , Val Accuracy: {val_accuracy}"
    )
end_time = datetime.now()
print(f"程序结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
torch.save(model, '100_5_model.pth')
plt.figure(figsize=(20, 5))
plt.plot(range(1, 20 + 1), train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('100_5 Gaussian mixture Training Loss over Epochs')
plt.legend()
plt.grid(True)
plt.show()