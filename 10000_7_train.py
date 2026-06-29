import sys

#sys.path.append(r"C:\Users\User\Desktop\kan\efficient-kan-master\src")
#from efficient_kan import KAN
sys.path.append(r"C:\Users\User\Desktop\kan\efficient-kan-master\src\efficient_kan")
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

features = []
targets = []

data = np.load('1000_7_train_data.npz')

features_1 = np.hstack((data['train_reshapdate_1'], data['train_reshapdate_v'], data['y_reshapin'],
                        data['train_sigma']))  # '''data['H_reshpin']'''',

targets_LDLC = np.hstack((data['train_reshapoutdate'], data['train_reshapoutV']))

train_size = 0.8
test_size = 1 - train_size  # 自动计算测试集比例

# 使用 train_test_split 函数分割数据集
X_train, X_test, y_train, y_test = train_test_split(features_1, targets_LDLC, test_size=test_size, random_state=42)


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
model = KAN([14, 14, 14, 14, 2]) #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
# Define optimizer
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
#optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.7)
#optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# Define learning rate scheduler
scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)

criterion = nn.MSELoss()
#criterion = nn.L1Loss()
train_losses = []
for epoch in range(30):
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
    # Validation
    model.eval()
    val_loss = 0
    val_accuracy = 0
    with torch.no_grad():
        for X_test, y_test in valloader:
            inputs = X_test.to(device, dtype=torch.float)
            output = model(inputs)
            val_loss += criterion(output, y_test.to(device)).item()

    val_loss /= len(valloader)
    # val_accuracy /= len(valloader)
    train_losses.append(val_loss)
    # Update learning rate
    scheduler.step()

    print(
        f"Epoch {epoch + 1}, Val Loss: {val_loss}"  # , Val Accuracy: {val_accuracy}"
    )

end_time = datetime.now()
print(f"程序结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")

torch.save(model, '1000_7_model.pth')
plt.figure(figsize=(30, 5))
plt.plot(range(1, 30 + 1), train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('1000_7 Gaussian mixture Training Loss over Epochs')
plt.legend()
plt.grid(True)
plt.show()