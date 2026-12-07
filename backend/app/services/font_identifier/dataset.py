"""PyTorch dataset for font classification.

Reads from folder-per-class structure with file list caching.
"""

import pickle
from pathlib import Path
from typing import Tuple, List

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

CACHE_FILE = "dataset_cache.pkl"


class FontDataset(Dataset):
    """Dataset that reads font images from folder-per-class structure.

    Each subfolder in root is a font class name containing .png images.
    Caches file list to disk for fast subsequent loads.
    """

    def __init__(self, root: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        cache_path = self.root / CACHE_FILE

        if cache_path.exists():
            print("Loading dataset from cache...")
            with open(cache_path, "rb") as f:
                data = pickle.load(f)
            self.classes = data["classes"]
            self.class_to_idx = data["class_to_idx"]
            self.samples = data["samples"]
        else:
            # Discover classes
            self.classes = sorted([
                d.name for d in self.root.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            ])
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

            # Collect all samples
            self.samples: List[Tuple[str, int]] = []
            for cls in self.classes:
                cls_dir = self.root / cls
                for img_path in cls_dir.glob("*.png"):
                    self.samples.append((str(img_path), self.class_to_idx[cls]))

            # Save cache
            print("Saving dataset cache...")
            with open(cache_path, "wb") as f:
                pickle.dump({
                    "classes": self.classes,
                    "class_to_idx": self.class_to_idx,
                    "samples": self.samples,
                }, f)

        print(f"FontDataset: {len(self.samples)} images, {len(self.classes)} classes")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def get_train_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomAffine(degrees=3, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
