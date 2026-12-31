"""Compare two land-use grids of the same place.

Try it:  python src/change.py demo/before.png demo/after.png
"""
import sys
from collections import Counter

import numpy as np
from PIL import Image

try:
    from src.predict import GROUPS, NO_DATA, TILE_KM2, LandUseModel, draw_boxes, percentages
except ModuleNotFoundError:      # when run as "python src/change.py"
    from predict import GROUPS, NO_DATA, TILE_KM2, LandUseModel, draw_boxes, percentages

BUILT_UP = GROUPS.index("Built-up")
FOREST = GROUPS.index("Forest")
FARMLAND = GROUPS.index("Farmland")


def match_sizes(before, after):
    """Both images must show the same area. Fix small size differences only."""
    if before.size == after.size:
        return before, after
    (w1, h1), (w2, h2) = before.size, after.size
    if abs(w1 - w2) > 0.02 * w1 or abs(h1 - h2) > 0.02 * h1:
        raise ValueError(f"The images have different sizes ({w1}x{h1} and {w2}x{h2}). "
                         "Download both with the same area and resolution.")
    return before, after.resize(before.size, Image.BILINEAR)


def compare(before, conf_before, after, conf_after, min_confidence=0.6):
    """A tile counts as changed only if the model is confident about both dates."""
    valid = (before != NO_DATA) & (after != NO_DATA)
    sure = valid & (conf_before >= min_confidence) & (conf_after >= min_confidence)
    changed = sure & (before != after)
    pairs = Counter(zip(before[changed].tolist(), after[changed].tolist()))
    return {
        "changed": changed,
        "new_built_up": changed & (after == BUILT_UP) & np.isin(before, [FOREST, FARMLAND]),
        "forest_loss": changed & (before == FOREST),
        "unsure": int((valid & ~sure).sum()),
        "valid": int(valid.sum()),
        "transitions": [
            {"From": GROUPS[a], "To": GROUPS[b], "Tiles": n, "Area (km²)": round(n * TILE_KM2, 2)}
            for (a, b), n in pairs.most_common()
        ],
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python src/change.py BEFORE AFTER")
    old, new = match_sizes(Image.open(sys.argv[1]), Image.open(sys.argv[2]))
    model = LandUseModel()
    g1, c1 = model.predict(old)
    g2, c2 = model.predict(new)
    result = compare(g1, c1, g2, c2)
    p1, p2 = percentages(g1), percentages(g2)
    print(f"{'':17s}{'Before':>8s}{'After':>8s}")
    for group in GROUPS:
        print(f"{group:17s}{p1[group]:7.1f}%{p2[group]:7.1f}%")
    print(f"\n{result['changed'].sum()} of {result['valid']} tiles changed")
    for row in result["transitions"]:
        print(f"  {row['From']} -> {row['To']}: {row['Tiles']} tiles, {row['Area (km²)']} km2")
    draw_boxes(new, result["changed"]).save("change_map.png")
    print("Saved change_map.png")
