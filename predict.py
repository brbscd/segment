
import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from dataset import BrainTumorDataset
from unet import UNet


# Настройки
DATASET_DIR = "dataset"
CHECKPOINT_PATH = "checkpoints_binary/best_model.pth"

SLICE_INDEX = 100       # Номер среза
DISPLAY_CHANNEL = 3     # Канал FLAIR

BASE_CHANNELS = 16
NUM_CLASSES = 2


def main():
    # Выбираем устройство
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    # Загружаем тестовую выборку
    dataset = BrainTumorDataset(
        root=DATASET_DIR,
        split="test",
        augment=False
    )

    print(f"Количество тестовых срезов: {len(dataset)}")

    # Проверяем номер среза
    if SLICE_INDEX >= len(dataset):
        raise ValueError(
            f"Срез {SLICE_INDEX} отсутствует. "
            f"Всего срезов: {len(dataset)}"
        )

    # Загружаем бинарную U-Net
    model = UNet(
        base_channels=BASE_CHANNELS,
        num_classes=NUM_CLASSES
    ).to(device)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Не найдены веса модели: {CHECKPOINT_PATH}"
        )

    model.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location=device)
    )

    model.eval()
    print("Модель успешно загружена!")

    # Получаем один срез
    image, mask = dataset[SLICE_INDEX]

    # Добавляем размер batch
    image_batch = image.unsqueeze(0).to(device)

    # Получаем предсказание
    with torch.no_grad():
        outputs = model(image_batch)
        prediction = torch.argmax(outputs, dim=1)

    prediction = prediction.squeeze(0).cpu().numpy()
    image = image.cpu().numpy()
    mask = mask.cpu().numpy()

    # Отображаем результаты
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image[DISPLAY_CHANNEL], cmap="gray")
    axes[0].set_title("Исходное МРТ (FLAIR)")

    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Истинная маска")

    axes[2].imshow(prediction, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Предсказание U-Net")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    # Сохраняем изображение
    os.makedirs("results_binary", exist_ok=True)
    save_path = f"results_binary/prediction_{SLICE_INDEX}.png"

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Результат сохранён: {save_path}")

    plt.show()


if __name__ == "__main__":
    main()
