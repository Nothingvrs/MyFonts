"""Test trained model on real images from Fonts Test directory."""

from pathlib import Path

import torch
from PIL import Image
from .inference import load_model, predict


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(device)

    test_dir = Path(__file__).resolve().parents[3].parent / "Fonts Test"
    test_fonts = [f.stem for f in sorted(test_dir.glob("*.*"))
                  if f.suffix.lower() in (".png", ".jpg", ".jpeg")]

    print(f"\nModel has {len(classes)} classes")
    print(f"Test images: {len(test_fonts)}\n")

    # Check which test fonts are in model
    in_db = [name for name in test_fonts if name in classes]
    not_in_db = [name for name in test_fonts if name not in classes]
    print(f"In model: {len(in_db)}/{len(test_fonts)}")
    if not_in_db:
        print(f"Missing: {', '.join(not_in_db)}")
    print()

    hits_top1 = 0
    hits_top3 = 0
    total = 0

    for img_file in sorted(test_dir.glob("*.*")):
        if img_file.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue

        expected = img_file.stem
        in_model = expected in classes

        img = Image.open(str(img_file)).convert("RGB")
        results = predict(model, img, classes, device, top_k=5)

        print(f"{'='*60}")
        print(f"Query: {img_file.name}  (expected: {expected}){'  [IN MODEL]' if in_model else ''}")

        for rank, (name, score) in enumerate(results, 1):
            marker = ""
            if rank == 1 and name.lower() == expected.lower():
                marker = " <-- TOP-1 HIT!"
                hits_top1 += 1
                hits_top3 += 1
            elif rank <= 3 and name.lower() == expected.lower():
                marker = " <-- TOP-3 HIT!"
                hits_top3 += 1
            elif name.lower() in expected.lower() or expected.lower() in name.lower():
                marker = " <-- partial match"
            print(f"  {rank}. {name:40s} ({score:.4f}){marker}")

        if in_model:
            total += 1

    print(f"\n{'='*60}")
    print(f"SUMMARY (fonts in model: {total}/{len(test_fonts)})")
    print(f"  Top-1: {hits_top1}/{total} = {100*hits_top1/total:.1f}%")
    print(f"  Top-3: {hits_top3}/{total} = {100*hits_top3/total:.1f}%")


if __name__ == "__main__":
    main()
