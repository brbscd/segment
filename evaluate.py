import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import BrainTumorDataset
from unet import UNet


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints_binary", "best_model.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_CHANNELS = 16
NUM_CLASSES = 2
BATCH_SIZE = 4


def evaluate():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Не найдены веса бинарной модели: {MODEL_PATH}. "
            "Сначала запусти train.py."
        )

    test_dataset = BrainTumorDataset(
        root=DATASET_DIR,
        split="test",
        augment=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    print("Количество тестовых срезов:", len(test_dataset))
    print("Устройство:", DEVICE)

    model = UNet(
        base_channels=BASE_CHANNELS,
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    weights = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
    model.load_state_dict(weights)
    model.eval()

    total_intersection = 0
    total_predicted = 0
    total_actual = 0

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Тестирование"):
            images = images.to(DEVICE, non_blocking=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)
            true_masks = masks.to(DEVICE)

            predicted_tumor = predictions == 1
            actual_tumor = true_masks == 1

            total_intersection += (predicted_tumor & actual_tumor).sum().item()
            total_predicted += predicted_tumor.sum().item()
            total_actual += actual_tumor.sum().item()

    denominator = total_predicted + total_actual
    dice = (
        2.0 * total_intersection / denominator
        if denominator > 0
        else float("nan")
    )

    print("\nРЕЗУЛЬТАТЫ ОЦЕНКИ БИНАРНОЙ МОДЕЛИ")
    print("=" * 50)
    print(f"Фон: класс 0")
    print(f"Вся опухоль (включая отёк): класс 1")
    print(f"Dice опухоли: {dice:.4f}")
    print(f"Предсказано опухолевых пикселей: {total_predicted:,}")
    print(f"Истинных опухолевых пикселей: {total_actual:,}")
    print("=" * 50)
    print("Оценка завершена!")


if __name__ == "__main__":
    evaluate()
