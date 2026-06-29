import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from datetime import datetime
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

# 记录并打印开始时间
start_time = datetime.now()
print(f"程序开始运行时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

# 定义CNN模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 第一层卷积：输入通道=1，输出通道=16，卷积核大小=3
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(64 * 10, 2)  # 展平后输入到全连接层，输出为 2
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.unsqueeze(1)  # 添加通道维度 (batch_size, channels, features) -> (batch_size, 1, 6)
        x = self.relu(self.conv1(x))  # 第一层卷积 (batch_size, 16, 6)
        x = self.relu(self.conv2(x))  # 第二层卷积 (batch_size, 32, 6)
#        x = self.relu(self.conv3(x))  # 第三层卷积 (batch_size, 64, 6)
        x = x.view(x.size(0), -1)     # 展平为 (batch_size, 64 * 6)
        x = self.fc(x)                # 全连接层输出 (batch_size, 2)
        return x

if __name__ == "__main__":
    # 训练和验证代码
    # 加载数据
    data = np.load('8_3_train_data.npz')  # 100_3_train_data.npz更改为实际文件名
    features_1 = np.hstack(
        (data['train_reshapdate_2'], data['train_reshapdate_v'], data['y_reshapin'], data['train_sigma']))

    targets_LDLC = np.hstack((data['train_reshapoutdate'], data['train_reshapoutV']))

    train_size = 0.8
    test_size = 1 - train_size

    # 使用 train_test_split 函数分割数据集
    X_train, X_test, y_train, y_test = train_test_split(features_1, targets_LDLC, test_size=test_size, random_state=42)

    # 转换为 Tensor
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    # 设置批次大小和数据加载器
    batch_size = 512
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 检查设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 模型、损失函数、优化器和学习率调度器
    model = SimpleCNN()
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)
    criterion = nn.MSELoss()

    # 训练和验证
    num_epochs = 20
    train_losses = []
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        # tqdm 进度条显示训练过程
        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}") as pbar:
            for i, (X_batch, y_batch) in enumerate(pbar):
                inputs = X_batch.to(device, dtype=torch.float)
                labels = y_batch.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                pbar.set_postfix({'Batch Loss': loss.item()})

        # 验证模型
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                inputs = X_batch.to(device, dtype=torch.float)
                labels = y_batch.to(device)
                outputs = model(inputs)
                val_loss += criterion(outputs, labels).item()

        # 记录验证损失和调整学习率
        val_loss /= len(test_loader)
        train_losses.append(val_loss)
        scheduler.step()

        print(f"Epoch {epoch+1}, Validation Loss: {val_loss}")

    torch.save(model, '100_3_CNN_model.pth')
    plt.figure(figsize=(20, 5))
    plt.plot(range(1, 20 + 1), train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('100_3 CNN Training Loss over Epochs')
    plt.legend()
    plt.grid(True)
    plt.show()
