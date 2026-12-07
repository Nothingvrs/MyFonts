"""Font identification inference using trained EfficientNet-B0.

Multi-scale patch extraction + weighted voting for robust predictions.
GPU-only.

Usage:
    python -m font_identifier.inference image.png
    python -m font_identifier.inference image.png --top-k 5
"""

import argparse
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import efficientnet_b0
from torchvision import transforms
from PIL import Image


CHECKPOINT_PATH = Path(__file__).parent / "weights" / "best_model.pth"

# Multi-scale patch sizes (scale factor relative to 224)
SCALES = [0.5, 0.75, 1.0, 1.25, 1.5]
PATCH_SIZE = 224


def load_model(device: torch.device):
    """Load trained EfficientNet-B0 from checkpoint."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    num_classes = ckpt["num_classes"]
    classes = ckpt["classes"]

    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=0.3, inplace=True),
        torch.nn.Linear(in_features, num_classes),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Model loaded: {num_classes} classes, trained for {ckpt['epoch']} epochs, "
          f"val_acc={ckpt['val_acc']:.1f}%")
    return model, classes


def extract_patches(img: Image.Image, scales: List[float] = SCALES) -> List[Image.Image]:
    """Extract multi-scale patches from image."""
    w, h = img.size
    patches = []

    for scale in scales:
        patch_w = int(PATCH_SIZE * scale)
        patch_h = int(PATCH_SIZE * scale)

        if patch_w > w or patch_h > h:
            # If patch is larger than image, resize image to fit
            resized = img.resize((patch_w, patch_h), Image.LANCZOS)
            patch = resized.resize((PATCH_SIZE, PATCH_SIZE), Image.LANCZOS)
            patches.append(patch)
            continue

        # Sliding window with stride
        stride_x = max(patch_w // 3, 1)
        stride_y = max(patch_h // 3, 1)

        for y in range(0, h - patch_h + 1, stride_y):
            for x in range(0, w - patch_w + 1, stride_x):
                crop = img.crop((x, y, x + patch_w, y + patch_h))
                patch = crop.resize((PATCH_SIZE, PATCH_SIZE), Image.LANCZOS)
                patches.append(patch)

    return patches


def predict(model, img: Image.Image, classes: List[str],
            device: torch.device, top_k: int = 5) -> List[Tuple[str, float]]:
    """Predict font from image using multi-scale patches + voting."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    patches = extract_patches(img)
    if not patches:
        return []

    # Batch inference on all patches
    batch = torch.stack([transform(p) for p in patches]).to(device)

    with torch.no_grad():
        logits = model(batch)
        probs = F.softmax(logits, dim=1)  # (N, num_classes)

    # Weighted average (center patches get higher weight)
    weights = torch.ones(probs.shape[0], device=device)
    # Patches from larger scales get slightly higher weight
    n_per_scale = len(patches) // len(SCALES)
    for i, scale in enumerate(SCALES):
        start = i * n_per_scale
        end = start + n_per_scale
        weights[start:end] = scale

    weights = weights / weights.sum()
    weighted_probs = (probs * weights.unsqueeze(1)).sum(dim=0)

    # Top-k
    topk_probs, topk_indices = weighted_probs.topk(top_k)
    results = [(classes[idx.item()], prob.item()) for prob, idx in zip(topk_probs, topk_indices)]

    return results


def main():
    parser = argparse.ArgumentParser(description="Font identification from image")
    parser.add_argument("image", help="Path to image file")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--debug", action="store_true", help="Print patch count info")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU required!")

    model, classes = load_model(device)
    img = Image.open(args.image).convert("RGB")

    if args.debug:
        patches = extract_patches(img)
        print(f"Extracted {len(patches)} patches from {img.size}")

    results = predict(model, img, classes, device, top_k=args.top_k)

    print(f"\nImage: {args.image}")
    print(f"{'Rank':<6} {'Font':<40} {'Score':<8}")
    print("-" * 54)
    for i, (name, score) in enumerate(results, 1):
        print(f"{i:<6} {name:<40} {score:.4f}")


if __name__ == "__main__":
    main()
