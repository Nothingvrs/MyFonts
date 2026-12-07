"""Generate synthetic training dataset for font classification — v3.

Features:
- Groups font files into families (Arial Bold, Arial Italic → "Arial")
- Generates N images per family (default 5000)
- Checkpoint/resume support (saves progress to checkpoint.json)
- Diverse texts, backgrounds, augmentations
"""

import json
import os
import random
import re
import time
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance


FONTS_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"
OUTPUT_DIR = Path("D:/MyFonts_dataset")
CHECKPOINT_FILE = OUTPUT_DIR / "checkpoint.json"

SAMPLE_TEXTS = [
    # Short Cyrillic
    "Привет", "Мир", "Тест", "Шрифт", "Москва",
    "Россия", "Добро", "Утро", "Вечер", "Ночь",
    # Medium Cyrillic
    "Проверка текста", "Привет мир", "Добро пожаловать",
    "Москва Петербург", "Тестовый образец", "Красивый шрифт",
    "Съешь ещё этих мягких французских булок",
    "Эй, жлоб! Где туз? Прячь юных съёмщиц в шкаф",
    # Long Cyrillic
    "АБВГДЕЖЗИКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдежзиклмнопрстуфхцчшщъыьэюя",
    "Съешь ещё этих мягких французских булок да выпей же чаю",
    # Latin
    "Hello World", "The quick brown fox",
    "Pack my box with five dozen liquor jugs",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
    "0123456789",
    "Design Typography Font",
    "Creative Studio Agency",
    # Mixed
    "Text 2024", "Logo Brand Style",
    "Sample Text Here", "Example Content",
    # Additional Cyrillic
    "Слово", "Буква", "Цифра", "Текст", "Стиль",
    "Широкая электрификация южных губерний",
    "Два часа мы ехали по бездорожью",
    "Каждый охотник желает знать где сидит фазан",
    "В чащах юга жил бы цитрус но фальшивый экземпляр",
    "Быстрая коричневая лиса перепрыгнула ленивую собаку",
    "Типографика это искусство оформления текста",
    "Гарнитура это совокупность шрифтов единых по рисунку",
    # Additional Latin
    "Modern Sans Serif Bold", "Classic Serif Regular",
    "Font 123 Test", "ABC абв 2024",
]

FONT_SIZES = [18, 24, 30, 36, 42, 48, 54, 60, 68, 76, 84, 92]
SAMPLES_PER_FAMILY = 5000
TARGET_SIZE = (224, 224)

# Common style suffixes to strip when grouping into families
STYLE_SUFFIXES = [
    r'\s*-\s*trial$', r'\s*-\s*demo$',
    r'\s*bold$', r'\s*italic$', r'\s*light$', r'\s*medium$',
    r'\s*regular$', r'\s*semibold$', r'\s*extrabold$', r'\s*thin$',
    r'\s*black$', r'\s*book$', r'\s*condensed$', r'\s*extended$',
    r'\s*heavy$', r'\s*narrow$', r'\s*wide$',
    r'\s*bold\s*italic$', r'\s*light\s*italic$', r'\s*medium\s*italic$',
    r'\s*semibold\s*italic$', r'\s*extrabold\s*italic$', r'\s*thin\s*italic$',
    r'\s*black\s*italic$', r'\s*book\s*italic$', r'\s*heavy\s*italic$',
    r'bold', r'italic', r'light', r'medium', r'regular',
    r'semibold', r'semibold', r'extrabold', r'thin', r'black',
    r'book', r'condensed', r'extended', r'heavy', r'narrow', r'wide',
    r'reg', r'bd', r'bdit', r'it', r'lt', r'md', r'bk',
]


def normalize_family_name(name: str) -> str:
    """Strip style suffixes to get family name."""
    # Remove file extension artifacts
    name = name.replace('_', ' ').replace('-', ' ')

    # Try to strip known suffixes (longest first)
    normalized = name.lower().strip()
    for suffix in sorted(STYLE_SUFFIXES, key=len, reverse=True):
        normalized = re.sub(suffix + r'$', '', normalized).strip()

    # Remove extra spaces
    normalized = re.sub(r'\s+', ' ', normalized).strip()

    # Capitalize first letter of each word
    if normalized:
        normalized = normalized.title()

    return normalized if normalized else name


def group_fonts_by_family(fonts: List[Tuple[str, str]]) -> Dict[str, List[Tuple[str, str]]]:
    """Group font files by family name."""
    families: Dict[str, List[Tuple[str, str]]] = {}

    for font_name, font_path in fonts:
        family = normalize_family_name(font_name)
        if family not in families:
            families[family] = []
        families[family].append((font_name, font_path))

    return families


def get_all_fonts(fonts_dir: Path) -> List[Tuple[str, str]]:
    fonts = []
    for ext in ["*.ttf", "*.otf"]:
        for f in fonts_dir.rglob(ext):
            fonts.append((f.stem, str(f)))
    return fonts


def load_checkpoint() -> Dict:
    """Load checkpoint from file."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"completed_families": [], "total_images": 0, "last_family": None}


def save_checkpoint(data: Dict):
    """Save checkpoint to file."""
    with open(CHECKPOINT_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def random_bg_solid() -> Image.Image:
    r = random.randint(160, 255)
    g = random.randint(160, 255)
    b = random.randint(160, 255)
    return Image.new("RGB", TARGET_SIZE, (r, g, b))


def random_bg_gradient() -> Image.Image:
    r1, g1, b1 = random.randint(160, 255), random.randint(160, 255), random.randint(160, 255)
    r2, g2, b2 = random.randint(160, 255), random.randint(160, 255), random.randint(160, 255)
    arr = np.zeros((*TARGET_SIZE[::-1], 3), dtype=np.uint8)
    for y in range(TARGET_SIZE[1]):
        t = y / TARGET_SIZE[1]
        arr[y, :] = [int(r1 + (r2 - r1) * t), int(g1 + (g2 - g1) * t), int(b1 + (b2 - b1) * t)]
    return Image.fromarray(arr)


def random_bg_noisy() -> Image.Image:
    base = random.randint(180, 240)
    arr = np.full((*TARGET_SIZE[::-1], 3), base, dtype=np.float32)
    noise = np.random.normal(0, 15, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def random_bg() -> Image.Image:
    r = random.random()
    if r < 0.4:
        return random_bg_solid()
    elif r < 0.7:
        return random_bg_gradient()
    else:
        return random_bg_noisy()


def random_fg_color() -> Tuple[int, int, int]:
    r = random.random()
    if r < 0.7:
        return (random.randint(0, 60), random.randint(0, 60), random.randint(0, 60))
    else:
        return (random.randint(0, 200), random.randint(0, 200), random.randint(0, 200))


def render_text_image(font_path: str, text: str, size: int,
                      fg: Tuple[int, int, int], bg: Image.Image) -> Optional[Image.Image]:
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

        canvas_w = max(tw + 40, 100)
        canvas_h = max(th + 40, 60)
        canvas = bg.copy()

        max_x = max(0, canvas_w - tw)
        max_y = max(0, canvas_h - th)
        x = random.randint(5, max(max_x, 5))
        y = random.randint(5, max(max_y, 5))

        draw = ImageDraw.Draw(canvas)
        draw.text((x, y), text, fill=fg, font=font)
        return canvas
    except Exception:
        return None


def augment_image(img: Image.Image) -> Image.Image:
    # Rotation (wider range)
    if random.random() < 0.5:
        angle = random.uniform(-15, 15)
        img = img.rotate(angle, fillcolor=(200, 200, 200), expand=False)

    # Perspective transform
    if random.random() < 0.3:
        w, h = img.size
        magnitude = random.randint(10, 30)
        coeffs = [
            random.uniform(-magnitude, magnitude) for _ in range(8)
        ]
        # Approximate perspective with affine transform
        img = img.transform(
            (w, h), Image.AFFINE,
            (1 + coeffs[0] / 100, coeffs[1] / 100, coeffs[2],
             coeffs[3] / 100, 1 + coeffs[4] / 100, coeffs[5]),
            fillcolor=(200, 200, 200),
        )

    # Blur (more diverse)
    if random.random() < 0.4:
        radius = random.uniform(0.3, 3.0)
        img = img.filter(ImageFilter.GaussianBlur(radius=radius))

    # Sharpen
    if random.random() < 0.25:
        img = img.filter(ImageFilter.SHARPEN)

    # Contrast
    if random.random() < 0.4:
        factor = random.uniform(0.5, 1.8)
        img = ImageEnhance.Contrast(img).enhance(factor)

    # Brightness
    if random.random() < 0.4:
        factor = random.uniform(0.6, 1.4)
        img = ImageEnhance.Brightness(img).enhance(factor)

    # Saturation
    if random.random() < 0.3:
        factor = random.uniform(0.5, 1.5)
        img = ImageEnhance.Color(img).enhance(factor)

    # Noise (more types)
    if random.random() < 0.5:
        arr = np.array(img, dtype=np.float32)
        noise_type = random.choice(["gaussian", "uniform", "salt_pepper"])
        if noise_type == "gaussian":
            noise = np.random.normal(0, random.uniform(3, 15), arr.shape)
        elif noise_type == "uniform":
            noise = np.random.uniform(-15, 15, arr.shape)
        else:
            noise = np.zeros(arr.shape)
            mask = np.random.random(arr.shape[:2]) < 0.05
            noise[mask] = random.choice([-100, 100])
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    # JPEG compression artifacts
    if random.random() < 0.35:
        import io
        buf = io.BytesIO()
        quality = random.randint(20, 80)
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")

    # Random crop
    if random.random() < 0.35:
        w, h = img.size
        crop_factor = random.uniform(0.65, 0.95)
        cw, ch = int(w * crop_factor), int(h * crop_factor)
        x1 = random.randint(0, max(0, w - cw))
        y1 = random.randint(0, max(0, h - ch))
        img = img.crop((x1, y1, x1 + cw, y1 + ch))
        img = img.resize(TARGET_SIZE, Image.LANCZOS)

    # Random erasing (simulate occlusion)
    if random.random() < 0.15:
        arr = np.array(img)
        h, w = arr.shape[:2]
        ew = random.randint(w // 10, w // 4)
        eh = random.randint(h // 10, h // 4)
        ex = random.randint(0, max(0, w - ew))
        ey = random.randint(0, max(0, h - eh))
        arr[ey:ey+eh, ex:ex+ew] = random.randint(150, 250)
        img = Image.fromarray(arr)

    return img


def crop_to_content(img: Image.Image, padding: int = 8) -> Image.Image:
    gray = img.convert("L")
    arr = np.array(gray)
    mask = arr < 180

    if not mask.any():
        return img

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]

    y1 = max(0, rows[0] - padding)
    y2 = min(arr.shape[0], rows[-1] + padding + 1)
    x1 = max(0, cols[0] - padding)
    x2 = min(arr.shape[1], cols[-1] + padding + 1)

    cropped = img.crop((x1, y1, x2, y2))
    return cropped


def process_family(family_name: str, font_variants: List[Tuple[str, str]],
                   output_dir: Path, samples: int = 5000) -> int:
    """Generate images for one font family (using all variants)."""
    family_dir = output_dir / family_name
    family_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for _ in range(samples):
        # Randomly pick a variant from this family
        variant_name, font_path = random.choice(font_variants)

        size = random.choice(FONT_SIZES)
        text = random.choice(SAMPLE_TEXTS)
        fg = random_fg_color()
        bg = random_bg()

        img = render_text_image(font_path, text, size, fg, bg)
        if img is None:
            continue

        img = augment_image(img)

        if random.random() < 0.7:
            img = crop_to_content(img, padding=random.randint(4, 15))

        if img.size != TARGET_SIZE:
            img = img.resize(TARGET_SIZE, Image.LANCZOS)

        fname = f"{family_name}_{count:05d}.png"
        img.save(family_dir / fname, quality=95)
        count += 1

    return count


def select_top_families(families: Dict[str, List[Tuple[str, str]]], n: int,
                        offset: int = 0) -> Dict[str, List[Tuple[str, str]]]:
    """Select N families starting from offset, sorted by variant count (most diverse first)."""
    sorted_families = sorted(families.items(), key=lambda x: len(x[1]), reverse=True)
    return dict(sorted_families[offset:offset + n])


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Font Dataset Generator v3")
    parser.add_argument("--num-families", type=int, default=500,
                        help="Number of font families to use (default: 500)")
    parser.add_argument("--family-offset", type=int, default=0,
                        help="Skip first N families (default: 0). Use 500 for second batch.")
    parser.add_argument("--samples-per-family", type=int, default=5000,
                        help="Images per family (default: 5000). Use 20000 for small datasets.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: D:/MyFonts_dataset)")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore checkpoint and start fresh")
    args = parser.parse_args()

    global OUTPUT_DIR, CHECKPOINT_FILE
    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        CHECKPOINT_FILE = OUTPUT_DIR / "checkpoint.json"

    print("=" * 60)
    print("Font Dataset Generator v3")
    print(f"  Families: {args.num_families} (offset: {args.family_offset})")
    print(f"  Images per family: {args.samples_per_family}")
    print(f"  Expected total: ~{args.num_families * args.samples_per_family:,} images")
    print(f"  Expected size: ~{args.num_families * args.samples_per_family * 40 / 1e9:.1f} GB")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 60)

    # Load checkpoint
    if args.fresh:
        checkpoint = {"completed_families": [], "total_images": 0}
        # Clear old data
        if OUTPUT_DIR.exists():
            import shutil
            shutil.rmtree(OUTPUT_DIR)
            print("Cleared old dataset")
    else:
        checkpoint = load_checkpoint()

    completed = set(checkpoint.get("completed_families", []))
    total_images = checkpoint.get("total_images", 0)

    if completed:
        print(f"Resuming from checkpoint: {len(completed)} families done, {total_images} images")

    print("Scanning fonts...")
    fonts = get_all_fonts(FONTS_DIR)
    print(f"Found {len(fonts)} font files")

    # Group by family
    families = group_fonts_by_family(fonts)
    print(f"Grouped into {len(families)} font families")

    # Select N families starting from offset
    families = select_top_families(families, args.num_families, offset=args.family_offset)
    print(f"Selected {len(families)} families (offset {args.family_offset}, sorted by variant count)")

    # Show top 10
    print("\nTop 10 families:")
    for i, (name, variants) in enumerate(list(families.items())[:10]):
        print(f"  {i+1}. {name}: {len(variants)} variants")

    # Filter out completed
    todo = {k: v for k, v in families.items() if k not in completed}
    print(f"\nRemaining: {len(todo)} families to process")

    if not todo:
        print("All families already processed!")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    processed = 0

    for i, (family_name, variants) in enumerate(todo.items()):
        family_t0 = time.time()

        n = process_family(family_name, variants, OUTPUT_DIR, samples=args.samples_per_family)
        total_images += n
        processed += 1

        # Save checkpoint after each family
        completed.add(family_name)
        checkpoint = {
            "completed_families": list(completed),
            "total_images": total_images,
            "last_family": family_name,
            "num_families": args.num_families,
            "samples_per_family": args.samples_per_family,
        }
        save_checkpoint(checkpoint)

        elapsed = time.time() - t0
        family_elapsed = time.time() - family_t0
        rate = processed / elapsed if elapsed > 0 else 0
        eta = (len(todo) - processed) / rate if rate > 0 else 0

        print(f"  [{processed}/{len(todo)}] {family_name}: {n} imgs ({family_elapsed:.1f}s) "
              f"| Total: {total_images} | ETA: {eta/60:.1f}min")

    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"DONE! Generated {total_images} images for {len(todo)} families")
    print(f"Time: {elapsed/60:.1f} minutes")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
