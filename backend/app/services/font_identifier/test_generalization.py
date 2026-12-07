"""Test model generalization: same 20 font families, NEW text phrases.

Generates test images with phrases NOT used during training,
then evaluates model accuracy on them.
"""

import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import torch

from .inference import load_model, predict

# Phrases NOT in training set (different from SAMPLE_TEXTS in generate_dataset.py)
TEST_TEXTS = [
    # New short phrases
    "Закат", "Рассвет", "Горизонт", "Пейзаж", "Портрет",
    "Композиция", "Архитектура", "Скульптура", "Мозаика", "Гобелен",
    # New medium phrases
    "Творческая мастерская", "Искусство и стиль",
    "Графический дизайн", "Визуальная культура",
    "Современное искусство", "Цветовая палитра",
    "Эстетика формы", "Пространство и время",
    # New long phrases
    "Каждый охотник желает знать, где сидит фазан",
    "Широкая электрификация южных губерний даст мощный толчок подъёму сельского хозяйства",
    # New Latin
    "Design is intelligence made visible",
    "Typography is the craft of endowing human language",
    "Beautiful fonts make beautiful documents",
    "Creativity is allowing yourself to make mistakes",
    "The quick brown fox jumps over the lazy dog",
    # Mixed
    "Шрифт 2026", "Типографика Русь",
    "Логотип Бренд Стиль", "Образец Текста Здесь",
]

FONT_SIZES = [24, 32, 40, 48, 56, 64, 72, 80]
TARGET_SIZE = (224, 224)
OUTPUT_DIR = Path(__file__).resolve().parents[3] / "test_generalization"

FONTS_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"

# The 20 families used in training
TRAINING_FAMILIES = [
    "Roboto", "Exo2", "Pfencoresanspro", "Lytigapro", "Mazzardm",
    "Montserrat", "Noahhead", "Noah", "Tipo Pëpel Cinta", "Piazzolla",
    "Alumnisans", "Firasans", "Bitter", "Qanelas", "Noahgrotesque",
    "Gilroy", "Mazzardh", "Noahtext", "Dinpro", "Mazzardl",
]


def random_bg():
    r = random.random()
    if r < 0.4:
        c = random.randint(160, 255)
        return Image.new("RGB", TARGET_SIZE, (c, c, c))
    elif r < 0.7:
        c1 = random.randint(160, 255)
        c2 = random.randint(160, 255)
        arr = np.zeros((*TARGET_SIZE[::-1], 3), dtype=np.uint8)
        for y in range(TARGET_SIZE[1]):
            t = y / TARGET_SIZE[1]
            v = int(c1 + (c2 - c1) * t)
            arr[y, :] = [v, v, v]
        return Image.fromarray(arr)
    else:
        base = random.randint(180, 240)
        arr = np.full((*TARGET_SIZE[::-1], 3), base, dtype=np.float32)
        noise = np.random.normal(0, 15, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


def random_fg():
    if random.random() < 0.7:
        return (random.randint(0, 60), random.randint(0, 60), random.randint(0, 60))
    return (random.randint(0, 200), random.randint(0, 200), random.randint(0, 200))


def render_image(font_path, text, size, fg, bg):
    try:
        font = ImageFont.truetype(font_path, size)
    except Exception:
        return None
    try:
        dummy = Image.new("RGB", (1, 1))
        draw = ImageDraw.Draw(dummy)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw < 5 or th < 5:
            return None
        canvas = bg.copy()
        x = random.randint(5, max(5, max(0, TARGET_SIZE[0] - tw)))
        y = random.randint(5, max(5, max(0, TARGET_SIZE[1] - th)))
        draw = ImageDraw.Draw(canvas)
        draw.text((x, y), text, fill=fg, font=font)
        return canvas
    except Exception:
        return None


def augment(img):
    if random.random() < 0.3:
        img = img.rotate(random.uniform(-5, 5), fillcolor=(200, 200, 200))
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.5)))
    if random.random() < 0.2:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3))
    if random.random() < 0.2:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
    return img


def find_font_file(family_name):
    """Find a font file for the given family name."""
    for ext in ["*.ttf", "*.otf"]:
        for f in FONTS_DIR.rglob(ext):
            if f.stem.lower().replace("-", " ").replace("_", " ") == family_name.lower().replace("-", " ").replace("_", " "):
                return str(f)
    # Try partial match
    for ext in ["*.ttf", "*.otf"]:
        for f in FONTS_DIR.rglob(ext):
            if family_name.lower() in f.stem.lower():
                return str(f)
    return None


def main():
    print("=" * 60)
    print("Generalization Test: 20 families, NEW phrases")
    print("=" * 60)

    # Find fonts for each family
    family_fonts = {}
    for family in TRAINING_FAMILIES:
        font_path = find_font_file(family)
        if font_path:
            family_fonts[family] = font_path
        else:
            print(f"  WARNING: No font found for {family}")

    print(f"\nFound fonts: {len(family_fonts)}/{len(TRAINING_FAMILIES)}")
    for family, path in family_fonts.items():
        print(f"  {family}: {Path(path).name}")

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(device)

    # Generate and test
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    hits_top1 = 0
    hits_top3 = 0
    hits_top5 = 0
    per_family = {f: {"total": 0, "top1": 0, "top3": 0, "top5": 0} for f in family_fonts}

    samples_per_family = 20  # 20 new images per family

    for family, font_path in family_fonts.items():
        print(f"\n--- {family} ---")
        family_hits = {"total": 0, "top1": 0, "top3": 0, "top5": 0}

        for i in range(samples_per_family):
            text = random.choice(TEST_TEXTS)
            size = random.choice(FONT_SIZES)
            fg = random_fg()
            bg = random_bg()

            img = render_image(font_path, text, size, fg, bg)
            if img is None:
                continue

            img = augment(img)
            if img.size != TARGET_SIZE:
                img = img.resize(TARGET_SIZE, Image.LANCZOS)

            # Save for reference
            img.save(OUTPUT_DIR / f"{family}_{i:03d}.png")

            # Predict
            results = predict(model, img, classes, device, top_k=5)
            predicted = results[0][0] if results else ""

            family_hits["total"] += 1
            total += 1

            is_top1 = predicted.lower() == family.lower()
            is_top3 = any(r[0].lower() == family.lower() for r in results[:3])
            is_top5 = any(r[0].lower() == family.lower() for r in results[:5])

            if is_top1:
                family_hits["top1"] += 1
                hits_top1 += 1
            if is_top3:
                family_hits["top3"] += 1
                hits_top3 += 1
            if is_top5:
                family_hits["top5"] += 1
                hits_top5 += 1

            marker = "OK" if is_top1 else ("TOP3" if is_top3 else ("TOP5" if is_top5 else "MISS"))
            print(f"  [{i+1:2d}] Expected: {family:20s} Got: {predicted:20s} [{marker}] "
                  f"(top1={results[0][1]:.3f})")

        per_family[family] = family_hits
        if family_hits["total"] > 0:
            print(f"  -> {family}: {family_hits['top1']}/{family_hits['total']} top-1, "
                  f"{family_hits['top3']}/{family_hits['total']} top-3")

    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    if total > 0:
        print(f"\nTotal images tested: {total}")
        print(f"  Top-1 accuracy: {hits_top1}/{total} = {100*hits_top1/total:.1f}%")
        print(f"  Top-3 accuracy: {hits_top3}/{total} = {100*hits_top3/total:.1f}%")
        print(f"  Top-5 accuracy: {hits_top5}/{total} = {100*hits_top5/total:.1f}%")

        print(f"\nPer-family breakdown:")
        for family, stats in per_family.items():
            if stats["total"] > 0:
                print(f"  {family:20s}: top1={stats['top1']}/{stats['total']} "
                      f"top3={stats['top3']}/{stats['total']} "
                      f"top5={stats['top5']}/{stats['total']}")
    else:
        print("No images generated!")

    print(f"\nTest images saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
