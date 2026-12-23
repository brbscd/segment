import os
import glob
from functools import lru_cache

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


NUM_CHANNELS = 4
RANDOM_SEED = 42


def normalize_image(image):
    image = image.astype(np.float32)
    nonzero_mask = image > 0

    if not nonzero_mask.any():
        return image

    mean = image[nonzero_mask].mean()
    std = image[nonzero_mask].std()
    image[nonzero_mask] = (image[nonzero_mask] - mean) / (std + 1e-8)

    return image


@lru_cache(maxsize=2)
def load_patient(image_path, label_path):
    image = nib.load(image_path).get_fdata(dtype=np.float32)
    mask = nib.load(label_path).get_fdata(dtype=np.float32)

    if image.ndim != 4 or image.shape[-1] != NUM_CHANNELS:
        raise ValueError(f"Ожидалось 4 канала МРТ: {image_path}")

    if image.shape[:3] != mask.shape:
        raise ValueError(f"Размеры МРТ и маски не совпадают: {image_path}")

    normalized_channels = []
    for channel_index in range(NUM_CHANNELS):
        normalized_channels.append(
            normalize_image(image[..., channel_index])
        )

    image = np.stack(normalized_channels, axis=0)

    mask = np.rint(mask).astype(np.int64)
    mask = (mask > 0).astype(np.int64)

    return image, mask


class BrainTumorDataset(Dataset):
    def __init__(self, root, split="train", augment=False):
        if split not in ("train", "val", "test"):
            raise ValueError("split должен быть train, val или test")

        self.root = root
        self.split = split
        self.augment = augment and split == "train"

        self.image_dir = os.path.join(root, "imagesTr")
        self.label_dir = os.path.join(root, "labelsTr")

        image_paths = glob.glob(os.path.join(self.image_dir, "*.nii.gz"))
        label_paths = glob.glob(os.path.join(self.label_dir, "*.nii.gz"))

        images = {
            os.path.basename(path): path
            for path in image_paths
            if not os.path.basename(path).startswith("._")
        }
        labels = {
            os.path.basename(path): path
            for path in label_paths
            if not os.path.basename(path).startswith("._")
        }

        if images.keys() != labels.keys():
            missing_labels = images.keys() - labels.keys()
            missing_images = labels.keys() - images.keys()
            raise ValueError(
                f"Изображения без масок: {missing_labels}\n"
                f"Маски без изображений: {missing_images}"
            )

        patient_names = sorted(images.keys())
        if not patient_names:
            raise FileNotFoundError("В папках не найдены файлы .nii.gz")

        rng = np.random.default_rng(RANDOM_SEED)
        indices = rng.permutation(len(patient_names))

        train_end = round(len(patient_names) * 0.70)
        val_end = round(len(patient_names) * 0.85)

        if split == "train":
            selected_indices = indices[:train_end]
        elif split == "val":
            selected_indices = indices[train_end:val_end]
        else:
            selected_indices = indices[val_end:]

        self.patients = []
        self.samples = []

        for index in selected_indices:
            patient_name = patient_names[index]
            image_path = images[patient_name]
            label_path = labels[patient_name]

            image_header = nib.load(image_path)
            label_header = nib.load(label_path)

            image_shape = image_header.shape
            mask_shape = label_header.shape

            if len(image_shape) != 4 or image_shape[-1] != NUM_CHANNELS:
                raise ValueError(f"Некорректное количество каналов: {image_path}")

            if image_shape[:3] != mask_shape:
                raise ValueError(f"Размеры МРТ и маски не совпадают: {image_path}")

            patient_index = len(self.patients)
            self.patients.append((image_path, label_path))

            for slice_index in range(mask_shape[2]):
                self.samples.append((patient_index, slice_index))

        print(f"\nВыборка: {split}")
        print(f"Количество пациентов: {len(self.patients)}")
        print(f"Количество срезов: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        patient_index, slice_index = self.samples[index]
        image_path, label_path = self.patients[patient_index]

        images, mask = load_patient(image_path, label_path)

        image = images[:, :, :, slice_index]
        target = mask[:, :, slice_index]

        image = torch.from_numpy(np.ascontiguousarray(image)).float()
        target = torch.from_numpy(np.ascontiguousarray(target)).long()

        if self.augment:
            if torch.rand(()) < 0.5:
                image = torch.flip(image, dims=(2,))
                target = torch.flip(target, dims=(1,))

            if torch.rand(()) < 0.5:
                image = torch.flip(image, dims=(1,))
                target = torch.flip(target, dims=(0,))

            rotations = int(torch.randint(0, 4, (1,)).item())
            if rotations:
                image = torch.rot90(image, rotations, dims=(1, 2))
                target = torch.rot90(target, rotations, dims=(0, 1))

        return image, target
