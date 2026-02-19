import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import os


# Определение генератора
class Generator(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Generator, self).__init__()
        self.map1 = nn.Linear(input_size, hidden_size)
        self.map2 = nn.Linear(hidden_size, hidden_size)
        self.map3 = nn.Linear(hidden_size, output_size)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.activation(self.map1(x))
        x = self.activation(self.map2(x))
        return self.map3(x)


# Определение дискриминатора
class Discriminator(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Discriminator, self).__init__()
        self.map1 = nn.Linear(input_size, hidden_size)
        self.map2 = nn.Linear(hidden_size, hidden_size)
        self.map3 = nn.Linear(hidden_size, output_size)
        self.activation = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.activation(self.map1(x))
        x = self.activation(self.map2(x))
        return self.sigmoid(self.map3(x))


# Функция для обучения дискриминатора
def train_discriminator(discriminator, images, optimizer, criterion):
    optimizer.zero_grad()
    real_labels = torch.ones(images.size(0), 1)
    fake_labels = torch.zeros(images.size(0), 1)
    outputs = discriminator(images)
    real_loss = criterion(outputs, real_labels)
    real_loss.backward()
    noise = torch.randn(images.size(0), latent_size)
    fake_images = generator(noise)
    outputs = discriminator(fake_images.detach())
    fake_loss = criterion(outputs, fake_labels)
    fake_loss.backward()
    optimizer.step()
    return real_loss + fake_loss


# Функция для обучения генератора
def train_generator(generator, discriminator_outputs, optimizer, criterion):
    optimizer.zero_grad()
    labels = torch.ones(discriminator_outputs.size(0), 1)
    loss = criterion(discriminator_outputs, labels)
    loss.backward()
    optimizer.step()
    return loss


# Настройка параметров
image_size = 28 * 28
hidden_size = 256
latent_size = 64
batch_size = 100
epochs = 200

# Загрузка данных
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5), (0.5))
])
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

# Инициализация генератора и дискриминатора
generator = Generator(latent_size, hidden_size, image_size)
discriminator = Discriminator(image_size, hidden_size, 1)

# Определение функции потерь и оптимизаторов
criterion = nn.BCELoss()
gen_optimizer = optim.Adam(generator.parameters(), lr=0.0002)
disc_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002)

# Создание директории для сохранения изображений
if not os.path.exists('generated_images'):
    os.makedirs('generated_images')

# Обучение GAN
for epoch in range(epochs):
    for i, (real_images, _) in enumerate(train_loader):
        real_images = real_images.view(-1, image_size)
        # Обучение дискриминатора
        disc_loss = train_discriminator(discriminator, real_images, disc_optimizer, criterion)
        # Генерация шума и обучение генератора
        noise = torch.randn(batch_size, latent_size)
        fake_images = generator(noise)
        disc_outputs = discriminator(fake_images)
        gen_loss = train_generator(generator, disc_outputs, gen_optimizer, criterion)

        if (i + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Step [{i + 1}/{len(train_loader)}], '
                  f'Discriminator Loss: {disc_loss.item()}, Generator Loss: {gen_loss.item()}')

    # Сохранение одного изображения после каждой эпохи
    noise = torch.randn(1, latent_size)
    generated_image = generator(noise).detach().view(28, 28)
    plt.imshow(generated_image, cmap='gray')
    plt.axis('off')
    plt.savefig(f'generated_images/epoch_{epoch + 1}_2.png')
    plt.close()
