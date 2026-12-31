"""Build a made-up before/after pair from EuroSAT tiles, to test the app.

The "city" is a random mosaic, not a real place. Because we choose every tile,
we know the right answer: 14 forest and 10 farmland tiles become residential.
Run:  python src/make_demo.py
"""
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TILE, GRID = 64, 12

LAYOUT = {"Forest": 50, "AnnualCrop": 36, "HerbaceousVegetation": 14, "Residential": 26, "River": 18}


def main():
    folders = [p.parent for p in (ROOT / "data").rglob("Forest") if p.is_dir()]
    if not folders:
        raise SystemExit("EuroSAT not found in data/. Run section 2 of train.ipynb first.")
    rng = random.Random(7)

    def tile(name):
        return rng.choice(sorted((folders[0] / name).glob("*.jpg")))

    names = [name for name, count in LAYOUT.items() for _ in range(count)]
    before = [(name, tile(name)) for name in names]
    after = list(before)
    for old, count in (("Forest", 14), ("AnnualCrop", 10)):
        spots = [i for i, (name, _) in enumerate(before) if name == old]
        for i in rng.sample(spots, count):
            after[i] = ("Residential", tile("Residential"))

    out = ROOT / "demo"
    out.mkdir(exist_ok=True)
    for label, tiles in (("before", before), ("after", after)):
        canvas = Image.new("RGB", (GRID * TILE, GRID * TILE))
        for i, (_, path) in enumerate(tiles):
            canvas.paste(Image.open(path).convert("RGB"), (i % GRID * TILE, i // GRID * TILE))
        canvas.save(out / f"{label}.png")
    print("Saved demo/before.png and demo/after.png")
    print("Expected: Forest 34.7% -> 25.0%, Farmland 25.0% -> 18.1%, Built-up 18.1% -> 34.7%, 24 tiles changed")


if __name__ == "__main__":
    main()
