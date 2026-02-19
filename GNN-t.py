import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Загрузка данных MNIST и предобработка
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST('data/', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('data/', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=True)


# Определение графовой нейронной сети
class GNN(nn.Module):
    def __init__(self):
        super(GNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2, 2)
        x = x.view(-1, 1024)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return torch.log_softmax(x, dim=1)


# Обучение модели
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()


def train(epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                       100. * batch_idx / len(train_loader), loss.item()))


def test():
    model.eval()
    test_loss = 0
    correct = 0
    misclassified_images = []
    misclassified_labels = []
    misclassified_predictions = []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            misclassified_mask = pred.eq(target.view_as(pred)).squeeze() == 0
            misclassified_images.append(data[misclassified_mask])
            misclassified_labels.append(target[misclassified_mask])
            misclassified_predictions.append(pred[misclassified_mask])

    test_loss /= len(test_loader.dataset)
    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

    # Отобразите изображения с ошибочными предсказаниями
    misclassified_images = torch.cat(misclassified_images)[:15]  # Сокращаем до 15 изображений
    misclassified_labels = torch.cat(misclassified_labels)[:15]
    misclassified_predictions = torch.cat(misclassified_predictions)[:15]
    plot_images(misclassified_images.cpu(), misclassified_labels.cpu(), misclassified_predictions.cpu())


def plot_images(images, labels, predicted_labels):
    num_images = len(images)
    num_rows = (num_images + 4) // 5  # Округление вверх
    num_cols = min(num_images, 5)

    plt.figure(figsize=(16, 2 * num_rows))
    for i in range(num_images):
        plt.subplot(num_rows, num_cols, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        plt.title(f"True: {labels[i]}, Predicted: {predicted_labels[i]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()


# Обучение и оценка модели с выводом изображений и ошибочных предсказаний
for epoch in range(1, 11):
    train(epoch)
    test()
