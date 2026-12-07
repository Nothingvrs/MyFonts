"""Generate synthetic test set and evaluate model on it.

Uses DIFFERENT texts and sizes than training to test generalization.
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

from .inference import load_model, predict


FONTS_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"
TEST_DIR = Path(__file__).resolve().parents[3] / "font_test_synthetic"

# Different texts from training set
TEST_TEXTS = [
    "Съешь ещё этих мягких французских булок",
    "Эй, жлоб! Где туз? Прячь юных съёмщиц в шкаф",
    "Широкая электрификация южных губерний",
    "За EXEMPLARY цену",
    "Лучший дизайн студия",
    "Креативный подход",
    "Современный стиль",
    "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
    "Съешь же ещё этих мягких французских булок да выпей чаю",
    "The quick brown fox jumps over the lazy dog",
    "Pack my box with five dozen liquor jugs",
    "Typography Design Agency Studio",
    "Creative Brand Identity Logo",
    "Premium Quality Professional",
    "Modern Elegant Classic Style",
]

TEST_SIZES = [26, 38, 50, 62, 74, 86]
NUM_TEST_FONTS = 200  # Test on 200 random fonts
IMAGES_PER_FONT = 3


def render_test_image(font_path: str, text: str, size: int) -> Image.Image:
    """Render text with slight variation from training style."""
    try:
        font = ImageFont.truetype(font_path, size)
    except Exception:
        return None

    try:
        dummy = Image.new("RGB", (1, 1))
        draw = ImageDraw.Draw(dummy)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        if tw < 5 or th < 5:
            return None

        # Slightly different background than training
        bg_r = random.randint(230, 255)
        bg_g = random.randint(230, 255)
        bg_b = random.randint(230, 255)

        canvas_w = max(tw + 30, 80)
        canvas_h = max(th + 30, 50)
        img = Image.new("RGB", (canvas_w, canvas_h), (bg_r, bg_g, bg_b))

        draw = ImageDraw.Draw(img)
        x = random.randint(5, max(10, canvas_w - tw - 5))
        y = random.randint(5, max(10, canvas_h - th - 5))
        draw.text((x, y), text, fill=(random.randint(0, 40), random.randint(0, 40), random.randint(0, 40)), font=font)

        # Light augmentations (different from training)
        if random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))
        if random.random() < 0.2:
            factor = random.uniform(0.8, 1.2)
            img = ImageEnhance.Contrast(img).enhance(factor)

        return img
    except Exception:
        return None


def main():
    # Get all fonts
    print("Scanning fonts...")
    all_fonts = []
    for ext in ["*.ttf", "*.otf"]:
        for f in FONTS_DIR.rglob(ext):
            all_fonts.append((f.stem, str(f)))
    print(f"Total fonts: {len(all_fonts)}")

    # Pick random subset for testing
    random.seed(42)
    test_fonts = random.sample(all_fonts, min(NUM_TEST_FONTS, len(all_fonts)))

    # Create test directory
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    # Generate test images
    print(f"Generating test images for {len(test_fonts)} fonts...")
    test_cases = []  # (image_path, expected_font_name)

    for font_name, font_path in test_fonts:
        font_dir = TEST_DIR / font_name
        font_dir.mkdir(exist_ok=True)

        for i in range(IMAGES_PER_FONT):
            text = random.choice(TEST_TEXTS)
            size = random.choice(TEST_SIZES)
            img = render_test_image(font_path, text, size)
            if img is None:
                continue

            fname = f"test_{i:02d}.png"
            fpath = font_dir / fname
            img.save(fpath, quality=95)
            test_cases.append((str(fpath), font_name))

    print(f"Generated {len(test_cases)} test images")

    # Load model and test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(device)

    hits_top1 = 0
    hits_top3 = 0
    total = 0
    not_in_model = 0

    print(f"\nTesting on {len(test_cases)} images...")
    t0 = time.time()

    for i, (img_path, expected) in enumerate(test_cases):
        if expected not in classes:
            not_in_model += 1
            continue

        img = Image.open(img_path).convert("RGB")
        results = predict(model, img, classes, device, top_k=3)

        total += 1
        predicted_names = [name for name, _ in results]

        if predicted_names[0].lower() == expected.lower():
            hits_top1 += 1
            hits_top3 += 1
        elif expected.lower() in [n.lower() for n in predicted_names]:
            hits_top3 += 1

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  [{i+1}/{len(test_cases)}] {rate:.1f} imgs/s, "
                  f"top-1: {hits_top1}/{total}={100*hits_top1/max(total,1):.1f}%, "
                  f"top-3: {hits_top3}/{total}={100*hits_top3/max(total,1):.1f}%")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"RESULTS ({elapsed:.1f}s)")
    print(f"  Total test images: {len(test_cases)}")
    print(f"  Fonts in model: {total}/{len(test_cases)} ({not_in_model} not in model)")
    if total > 0:
        print(f"  Top-1 accuracy: {hits_top1}/{total} = {100*hits_top1/total:.1f}%")
        print(f"  Top-3 accuracy: {hits_top3}/{total} = {100*hits_top3/total:.1f}%")


if __name__ == "__main__":
    main()
