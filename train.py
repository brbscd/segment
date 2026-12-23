import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import BrainTumorDataset
from unet import UNet


# ==========================================
# НАСТРОЙКИ
# ==========================================

# Для первого запуска оставляем быстрый режим.
# После проверки можно установить QUICK_MODE = False.
QUICK_MODE = True

RANDOM_SEED = 42

if QUICK_MODE:
    EPOCHS = 3
    BATCH_SIZE = 4
    MAX_TRAIN_SLICES = 1500
    MAX_VAL_SLICES = 300
else:
    EPOCHS = 20
    BATCH_SIZE = 4
    MAX_TRAIN_SLICES = None
    MAX_VAL_SLICES = None

LEARNING_RATE = 0.001
BASE_CHANNELS = 16
NUM_CLASSES = 2

# Новая папка, чтобы не перезаписать старую четырёхклассовую модель.
CHECKPOINT_DIR = "checkpoints_binary"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ==========================================
# УСТРОЙСТВО И СЛУЧАЙНОСТЬ
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Устройство:", device)

if device.type == "cuda":
    print("Видеокарта:", torch.cuda.get_device_name(0))

USE_AMP = device.type == "cuda"

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ==========================================
# ДАТАСЕТЫ
# ==========================================

train_dataset = BrainTumorDataset(
    root="dataset",
    split="train",
    augment=True
)

val_dataset = BrainTumorDataset(
    root="dataset",
    split="val",
    augment=False
)


def create_subset(dataset, max_slices):
    """Выбирает подмножество срезов и сортирует индексы для чтения по пациентам."""
    if max_slices is None or max_slices >= len(dataset):
        return dataset

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    indices = torch.randperm(len(dataset), generator=generator)[:max_slices]
    indices = sorted(indices.tolist())

    return Subset(dataset, indices)


train_dataset = create_subset(train_dataset, MAX_TRAIN_SLICES)
val_dataset = create_subset(val_dataset, MAX_VAL_SLICES)

print("\nОбучающих срезов:", len(train_dataset))
print("Проверочных срезов:", len(val_dataset))

# Важно: shuffle=False сохраняет последовательность срезов одного пациента.
# Это позволяет использовать кэш двух объёмов и не перечитывать NIfTI постоянно.
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)


# ==========================================
# МОДЕЛЬ
# ==========================================

model = UNet(
    base_channels=BASE_CHANNELS,
    num_classes=NUM_CLASSES
).to(device)

print("\nКоличество параметров:", sum(p.numel() for p in model.parameters()))


# ==========================================
# LOSS: ВЗВЕШЕННАЯ CROSS ENTROPY + DICE
# ==========================================

# Ошибки на опухолевых пикселях получают больший вес.
class_weights = torch.tensor([0.25, 1.0], dtype=torch.float32, device=device)
criterion = nn.CrossEntropyLoss(weight=class_weights)


def dice_loss(logits, targets):
    probabilities = torch.softmax(logits, dim=1)[:, 1]
    targets = (targets == 1).float()

    intersection = (probabilities * targets).sum(dim=(1, 2))
    denominator = probabilities.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))

    dice = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return 1.0 - dice.mean()


def loss_function(logits, targets):
    return criterion(logits, targets) + dice_loss(logits, targets)


# ==========================================
# OPTIMIZER И AMP
# ==========================================

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)


# ==========================================
# DICE ПО ВСЕМ ПИКСЕЛЯМ ВЫБОРКИ
# ==========================================

def calculate_epoch_dice(model, loader):
    model.eval()

    total_intersection = 0
    total_denominator = 0

    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Проверка"):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=USE_AMP):
                logits = model(images)

            predictions = torch.argmax(logits, dim=1)

            pred_tumor = predictions == 1
            true_tumor = masks == 1

            total_intersection += (pred_tumor & true_tumor).sum().item()
            total_denominator += pred_tumor.sum().item() + true_tumor.sum().item()

    if total_denominator == 0:
        return 1.0

    return 2.0 * total_intersection / total_denominator


# ==========================================
# ОБУЧЕНИЕ
# ==========================================

best_score = -1.0
total_start = time.time()

for epoch in range(EPOCHS):
    epoch_start = time.time()
    model.train()
    running_loss = 0.0

    progress = tqdm(train_loader, desc=f"Эпоха {epoch + 1}/{EPOCHS}")

    for images, masks in progress:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=USE_AMP):
            logits = model(images)
            loss = loss_function(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        progress.set_postfix(loss=f"{loss.item():.4f}")

    train_loss = running_loss / max(len(train_loader), 1)
    val_dice = calculate_epoch_dice(model, val_loader)

    scheduler.step(val_dice)
    epoch_time = time.time() - epoch_start

    print(
        f"\nЭпоха {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Dice: {val_dice:.4f} | "
        f"Время: {epoch_time:.1f} сек."
    )

    if val_dice > best_score:
        best_score = val_dice
        torch.save(
            model.state_dict(),
            os.path.join(CHECKPOINT_DIR, "best_model.pth")
        )
        print("Лучшая модель сохранена!")

    torch.save(
        model.state_dict(),
        os.path.join(CHECKPOINT_DIR, "last_model.pth")
    )

total_time = time.time() - total_start

print("\nОбучение завершено!")
print(f"Лучший Validation Dice: {best_score:.4f}")
print(f"Общее время: {total_time / 60:.2f} мин.")
print("Веса сохранены в:", CHECKPOINT_DIR)
