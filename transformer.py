import torch
import torch.nn as nn
from torch.nn import functional as F
import time

# Задание случайного зерна для воспроизводимости
torch.manual_seed(42)

# Определение параметров обучения и модели
batch_size = 32 # в каждой итерации модель получает 32 последовательности символов для обработки
block_size = 32 # в каждом батче используется последовательность длиной 32 токена
max_iters = 3500 # обучение будет продолжаться до достижения этого количества итераций
eval_interval = 500 # модель будет оцениваться каждые 500 итераций обучения
eval_iters = 200 #  для каждой оценки будут использованы 200 итераций обучения
learning_rate = 0.001 # 0.001 указывает на то, что веса модели будут обновляться с небольшими шагами
n_emb = 36 # каждый токен и каждая позиция будут представлены вектором размерности 36
n_layer = 6 # 6 указывает на то, что модель будет состоять из 6 блоков
n_head = 6 # Значение 6 означает, что модель будет иметь 6 голов
head_size = n_emb // n_head
dropout = 0.2 # Это вероятность прореживания (dropout), которая указывает на то, какую долю элементов обнулять на каждом обновлении входных данных. Значение 0.2 означает, что 20% элементов будет обнулено.
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Чтение входного текста из файла и предобработка данных
with open('input_Onegin.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text))) # содержит все уникальные символы, используемые в тексте.
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])
data = torch.tensor(encode(text), dtype=torch.long) # текст кодируется в числовое представление с помощью функции
n = int(len(data) * 0.9) # определяется индекс, который разделяет данные на обучающий и валидационный наборы
train_data = data[:n]
val_data = data[n:]

# Функция для получения батча данных
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

# Функция для оценки функции потерь модели
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for z in range(eval_iters):
            xb, yb = get_batch(split)
            logits, loss = model(xb, yb)
            losses[z] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

'''Модули внимания:

Head: Один из блоков внимания, включающий линейные слои для ключей, запросов и значений,
 а также маску для предотвращения взаимодействия с будущими токенами.
MultiHeadAttention: Несколько голов внимания, каждая из которых выполняет внимание параллельно.
 Результаты каждой головы объединяются и преобразуются в единое пространство.'''
# Определение компонентов трансформера: MultiHeadAttention, FeedForward и Block
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        # Определение линейных слоев для ключей, запросов и значений
        self.key = nn.Linear(n_emb, head_size, bias=False)
        self.query = nn.Linear(n_emb, head_size, bias=False)
        self.value = nn.Linear(n_emb, head_size, bias=False)
        # Маска для предотвращения взаимодействия с "будущими" токенами
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        # Преобразование тензора в пространство ключей, запросов и значений
        k = self.key(x)
        q = self.query(x)
        # Вычисление весов для входных токенов
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        # Применение маски
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        # Применение softmax и dropout
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        # Вычисление взвешенной суммы значений
        out = wei @ v
        return out

# Определение блока Multi-Head Attention
class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(n_head)])
        # Преобразование выходов голов в единое пространство
        self.proj = nn.Linear(n_head * head_size, n_emb)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Объединение выходов голов в единое пространство
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        # Преобразование вектора признаков
        out = self.dropout(self.proj(out))
        return out

'''FeedForward сеть:

FeedForward: Состоит из двух полносвязных слоев с функцией активации ReLU между ними.
 Это слой прямого прохода внутри каждого блока трансформера.'''
class FeedForward(nn.Module):
    def __init__(self, n_emb):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_emb, 4 * n_emb),
            nn.ReLU(),
            nn.Linear(n_emb * 4, n_emb),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # Прямой проход через нейронную сеть
        return self.net(x)

'''Block: Одно из основных строительных блоков трансформера, содержащее многоядерное внимание и feedforward сеть.
 Включает в себя слои нормализации.'''
class Block(nn.Module):
    def __init__(self, n_emb, n_head):
        super().__init__()
        '''МОДУЛИ ВНИМАНИЯ'''
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffd = FeedForward(n_emb)
        self.ln1 = nn.LayerNorm(n_emb)
        self.ln2 = nn.LayerNorm(n_emb)

    def forward(self, x):
        # Применение Multi-Head Attention и FeedForward
        x = x + self.sa(self.ln1(x))
        x = x + self.ffd(self.ln2(x))
        return x

# Определение языковой модели на основе трансформера


class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        '''EMBEDDING СЛОИ:
self.token_embedding_table: Эмбеддинги для токенов. Каждый токен представлен вектором размерности n_emb.
self.position_embedding_table: Эмбеддинги для позиций. Позиционные эмбеддинги используются для представления порядка слов в последовательности.
        '''
        self.token_embedding_table = nn.Embedding(vocab_size, n_emb)
        self.position_embedding_table = nn.Embedding(vocab_size, n_emb)
        # Слои трансформера
        self.blocks = nn.Sequential(*[Block(n_emb, n_head=n_head) for _ in range(n_layer)])
        '''Финальные слои:
self.ln_f: Слой нормализации после последнего блока трансформера.
self.lm_head: Линейный слой для прогнозирования следующего токена в последовательности.'''
        self.ln_f = nn.LayerNorm(n_emb)
        # Голова для прогнозирования следующего токена
        self.lm_head = nn.Linear(n_emb, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # Инициализация весов модели
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.2)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.2)


    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        # Объединение эмбеддингов токенов и позиций
        x = tok_emb + pos_emb
        # Применение блоков трансформера
        x = self.blocks(x)
        # Нормализация
        x = self.ln_f(x)
        # Прогнозирование следующего токена
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            # Расчет функции потерь
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        # Генерация текста
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, loss = self.forward(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# Создание экземпляра модели
model = LanguageModel()
m = model.to(device)
optimizer = torch.optim.AdamW(m.parameters(), learning_rate)

# Вывод количества параметров модели
print(sum(p.numel() for p in m.parameters()) / 1e6, "M params")

# Обучение модели
for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss{losses['train']: .4f}, val_loss {losses['val']: .4f}")
    xb, yb = get_batch('train')
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# Генерация текста с помощью обученной модели
print(decode(m.generate(idx=torch.zeros((1, 1), dtype=torch.long, device=device), max_new_tokens=500)[0].tolist()))
print('--------------------------------------------------')
print(decode(m.generate(idx=torch.zeros((1, 1), dtype=torch.long, device=device), max_new_tokens=2000)[0].tolist()))
