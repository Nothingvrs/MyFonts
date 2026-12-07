"""Find missing test fonts in font database."""

from pathlib import Path

fonts_dir = Path(__file__).resolve().parents[3] / "assets" / "fonts"
files = {f.stem.lower(): str(f) for f in fonts_dir.iterdir() if f.suffix.lower() in (".ttf", ".otf")}

missing = ["augustaModern", "augustinaScript", "australianSkate", "BrianJames",
           "BrushType SemiBold", "CasualContactMF", "MartAWX", "OPTIBlast"]

for name in missing:
    key = name.lower().replace(" ", "")
    found = [(k, v) for k, v in files.items() if key in k.replace(" ", "")]
    if found:
        for k, v in found[:3]:
            print(f"  {name:25s} -> {k}: {v}")
    else:
        # Try partial match
        parts = name.lower().split()
        found2 = [(k, v) for k, v in files.items() if any(p in k for p in parts)]
        if found2:
            for k, v in found2[:3]:
                print(f"  {name:25s} -> {k}: {v} (partial)")
        else:
            print(f"  {name:25s} -> NOT FOUND")
