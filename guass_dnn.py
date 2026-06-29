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

# 定义神经网络模型
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(20, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

if __name__ == "__main__":
    # 训练和验证代码
    # 加载数据
    data = np.load('gaussian_dataset.npz')#100_3_train_data.npz 100_5_data.npz
    features = data['inputs']
    targets = data['outputs']

    train_size = 0.8
    test_size = 1 - train_size

    # 使用 train_test_split 函数分割数据集
    X_train, X_test, y_train, y_test = train_test_split(features, targets, test_size=test_size, random_state=42)

    # 转换为 Tensor
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    # 设置批次大小和数据加载器
    batch_size = 256
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 检查设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # 模型、损失函数、优化器和学习率调度器
    model = SimpleNN()
    model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)
    criterion = nn.MSELoss()

    # 训练和验证
    num_epochs = 10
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

    plt.figure(figsize=(10, 5))
    plt.plot(range(1, 10 + 1), train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('6 Gaussian multiply DNN')
    plt.legend()
    plt.grid(True)
    plt.show()