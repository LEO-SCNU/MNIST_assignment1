import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
import torch.nn as nn
import torch.optim as optim
import os

torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ======================== 数据准备 ========================
transform = transforms.Compose([transforms.ToTensor()])

trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

batch_size = 64
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)

print(f"训练集大小: {len(trainset)}，测试集大小: {len(testset)}")

X_train = trainset.data.numpy().reshape(-1, 784) / 255.0
y_train = trainset.targets.numpy()
X_test = testset.data.numpy().reshape(-1, 784) / 255.0
y_test = testset.targets.numpy()

# ======================== 1. KNN ========================
print("\n" + "="*50)
print("KNN 部分")
print("="*50)

print("计算每个测试样本的前10个邻居...")
knn10 = NearestNeighbors(n_neighbors=10, metric='manhattan')
knn10.fit(X_train)
distances, indices = knn10.kneighbors(X_test)

accuracies_knn = []
K_range = range(1, 11)

for K in K_range:
    preds = []
    for i in range(len(X_test)):
        k_indices = indices[i, :K]
        k_distances = distances[i, :K]
        k_labels = y_train[k_indices]
        unique_labels, counts = np.unique(k_labels, return_counts=True)
        max_count = np.max(counts)
        candidates = unique_labels[counts == max_count]
        if len(candidates) == 1:
            pred = candidates[0]
        else:
            total_dist = {}
            for label in candidates:
                mask = (k_labels == label)
                total_dist[label] = np.sum(k_distances[mask])
            pred = min(total_dist, key=total_dist.get)
        preds.append(pred)
    acc = np.mean(preds == y_test)
    accuracies_knn.append(acc)
    print(f"K={K} 准确率: {acc*100:.2f}%")

plt.figure()
plt.plot(K_range, accuracies_knn, marker='o')
plt.xlabel('K')
plt.ylabel('Accuracy')
plt.title('KNN Accuracy vs K')
plt.grid(True)
plt.show()
print("KNN complete")

# ======================== 2. MLP ========================
print("\n" + "="*50)
print("MLP 部分")
print("="*50)

class MLP(nn.Module):
    def __init__(self, hidden_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(784, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def train_model(model, trainloader, testloader, epochs=20, device='cpu'):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = correct / total
    return accuracy

hidden_sizes = [4, 8, 16, 32, 64, 128, 256]
acc_mlp = []

for hidden in hidden_sizes:
    print(f"训练 MLP，隐藏层大小={hidden}")
    model = MLP(hidden_size=hidden)
    acc = train_model(model, trainloader, testloader, epochs=20, device=device)
    acc_mlp.append(acc)
    print(f"准确率: {acc*100:.2f}%")

plt.figure()
plt.plot(hidden_sizes, acc_mlp, marker='o')
plt.xlabel('Hidden Layer Size')
plt.ylabel('Accuracy')
plt.title('MLP Accuracy vs Hidden Size')
plt.xscale('log')
plt.grid(True)
plt.show()

# ======================== 3. LeNet-5 ========================
print("\n" + "="*50)
print("LeNet-5 部分")
print("="*50)

class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)   # 28 -> 24
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)  # 24 -> 12
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)  # 12 -> 8
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)  # 8 -> 4
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = x.view(-1, 16 * 4 * 4)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model_lenet = LeNet5()
acc_lenet = train_model(model_lenet, trainloader, testloader, epochs=20, device=device)
print(f"LeNet-5 准确率: {acc_lenet*100:.2f}%")

# ======================== 4. CAN ========================
print("\n" + "="*50)
print("CAN 部分")
print("="*50)

class CAN(nn.Module):
    def __init__(self, channels=32):
        super(CAN, self).__init__()
        self.conv1 = nn.Conv2d(1, channels, kernel_size=3, padding=1)
        self.lrelu1 = nn.LeakyReLU(0.2)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2)
        self.lrelu2 = nn.LeakyReLU(0.2)
        self.conv3 = nn.Conv2d(channels, channels, kernel_size=3, padding=4, dilation=4)
        self.lrelu3 = nn.LeakyReLU(0.2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels, 10)

    def forward(self, x):
        x = self.lrelu1(self.conv1(x))
        x = self.lrelu2(self.conv2(x))
        x = self.lrelu3(self.conv3(x))
        x = self.gap(x)
        x = x.view(-1, x.size(1))
        x = self.fc(x)
        return x

channel_list = [16, 32, 64]
acc_can = {}

for ch in channel_list:
    print(f"训练 CAN，通道数={ch}")
    model_can = CAN(channels=ch)
    acc = train_model(model_can, trainloader, testloader, epochs=20, device=device)
    acc_can[ch] = acc
    print(f"准确率: {acc*100:.2f}%")

print("\nCAN 不同通道数准确率汇总:")
for ch, acc in acc_can.items():
    print(f"通道数={ch}: {acc*100:.2f}%")

print("\n所有实验完成！")