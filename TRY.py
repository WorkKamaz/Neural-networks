import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import matplotlib.pyplot as plt

# Загрузка данных MNIST и предобработка
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST('data/', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST('data/', train=False, download=True, transform=transform)

# Уменьшаем размер пакета (batch size) для ускорения обучения
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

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
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

# Вывод изображений с их классификацией
def plot_images(images, labels, predicted_labels):
    plt.figure(figsize=(15, 15))
    num_images = min(len(images), 25)
    for i in range(num_images):
        plt.subplot(5, 5, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        true_label = labels[i] if labels[i] is not None else 'N/A'
        plt.title(f"True: {true_label}, Predicted: {predicted_labels[i]}")
        plt.axis('off')
    plt.show()

# Пользовательский Dataset для загрузки изображений из папки
class CustomImageDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_paths = [os.path.join(image_dir, img) for img in os.listdir(image_dir) if img.endswith('.png')]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L')  # Конвертация изображения в градации серого
        image = image.resize((28, 28))  # Изменение размера изображения
        if self.transform:
            image = self.transform(image)
        return image

# Функция для классификации изображений из папки и вывода результатов
def classify_custom_images(model, image_folder):
    custom_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    custom_dataset = CustomImageDataset(image_folder, transform=custom_transform)
    custom_loader = DataLoader(custom_dataset, batch_size=25, shuffle=False)

    model.eval()
    with torch.no_grad():
        for images in custom_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            plot_images(images.cpu(), [None] * len(predicted), predicted.cpu())

# Обучение и оценка модели с выводом изображений
for epoch in range(1, 3):
    train(epoch)
    test()
    # Получение предсказаний модели для некоторых изображений из тестового набора
    images, labels = next(iter(test_loader))
    images, labels = images[:25], labels[:25]  # Выводим только первые 25 изображений
    images = images.to(device)
    outputs = model(images)
    _, predicted = torch.max(outputs, 1)
    plot_images(images.cpu(), labels.cpu(), predicted.cpu())

# Классификация изображений из папки generated_images
classify_custom_images(model, 'generated_images/')
