"""Turn one satellite image into a land-use map.

Try it:  python src/predict.py demo/before.png
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.pth"
HAZE_MODEL_PATH = ROOT / "models" / "model_haze.pth"    # made by notebooks/train_haze.ipynb

TILE = 64            # EuroSAT images are 64 x 64 pixels
METRES_PER_PIXEL = 10
TILE_KM2 = (TILE * METRES_PER_PIXEL / 1000) ** 2    # 0.4096 square km

# The 10 EuroSAT classes are merged into 5 groups. This hides small mix-ups,
# such as one crop type for another, that would look like real change.
GROUPS = ["Forest", "Farmland", "Other vegetation", "Built-up", "Water"]
CLASS_TO_GROUP = {
    "Forest": "Forest",
    "AnnualCrop": "Farmland", "PermanentCrop": "Farmland", "Pasture": "Farmland",
    "HerbaceousVegetation": "Other vegetation",
    "Residential": "Built-up", "Industrial": "Built-up", "Highway": "Built-up",
    "River": "Water", "SeaLake": "Water",
}
COLORS = {
    "Forest": (27, 120, 55), "Farmland": (240, 200, 60), "Other vegetation": (166, 217, 106),
    "Built-up": (215, 48, 39), "Water": (49, 130, 189),
}
NO_DATA = -1


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LandUseModel:
    """Loads model.pth and prepares tiles exactly as the training notebook did."""

    def __init__(self, path=MODEL_PATH):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.device = pick_device()
        self.classes, self.size = saved["classes"], saved["size"]
        self.mean = torch.tensor(saved["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(saved["std"]).view(1, 3, 1, 1)
        self.net = resnet18(weights=None)
        self.net.fc = nn.Linear(self.net.fc.in_features, len(self.classes))
        self.net.load_state_dict(saved["state_dict"])
        self.net.eval().to(self.device)
        # group_matrix[class, group] = 1 when the class belongs to the group
        self.group_matrix = torch.zeros(len(self.classes), len(GROUPS))
        for i, name in enumerate(self.classes):
            self.group_matrix[i, GROUPS.index(CLASS_TO_GROUP[name])] = 1

    def split(self, image):
        """Cut an image into tiles. Returns (tiles, rows, cols)."""
        rgba = np.array(image.convert("RGBA"))
        rows, cols = rgba.shape[0] // TILE, rgba.shape[1] // TILE
        if rows == 0 or cols == 0:
            raise ValueError(f"The image must be at least {TILE} x {TILE} pixels.")
        tiles = (rgba[:rows * TILE, :cols * TILE]
                 .reshape(rows, TILE, cols, TILE, 4).swapaxes(1, 2).reshape(-1, TILE, TILE, 4))
        return tiles, rows, cols

    def prepare(self, tiles):
        """Scale, resize and normalize tiles exactly as in training."""
        x = torch.from_numpy(tiles[..., :3].copy()).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return ((x - self.mean) / self.std).to(self.device)

    @torch.no_grad()
    def probabilities(self, image, batch_size=64):
        """Return (scores, cloudy). scores[row, col, group] is NaN where there is no data."""
        tiles, rows, cols = self.split(image)
        scores = [self.net(self.prepare(tiles[i:i + batch_size])).softmax(1).cpu() @ self.group_matrix
                  for i in range(0, len(tiles), batch_size)]
        scores = torch.cat(scores).numpy()

        rgb = tiles[..., :3].astype(int)
        # Transparent or pure black tiles have no satellite data in them.
        empty = ((tiles[..., 3] == 0) | (rgb.max(-1) == 0)).mean((1, 2)) > 0.5
        scores[empty] = np.nan
        # Cloud is bright and colourless.
        cloudy = ((rgb.min(-1) > 200) & (rgb.max(-1) - rgb.min(-1) < 40)).mean((1, 2)) > 0.25
        return scores.reshape(rows, cols, -1), cloudy.reshape(rows, cols)

    def predict(self, image):
        """Return (groups, confidence) for one image: two grids with one value per tile."""
        return decide([self.probabilities(image)])


def decide(days):
    """Average the scores of several days and pick the best group for each tile.

    A cloudy tile is ignored on that day, unless it looks cloudy on every day
    (then it is probably a bright roof, not a cloud).
    """
    scores = np.stack([s for s, _ in days])
    cloudy = np.stack([c for _, c in days]) | np.isnan(scores[..., 0])
    use = np.where(cloudy.all(0), ~np.isnan(scores[..., 0]), ~cloudy)
    total = np.where(use[..., None], np.nan_to_num(scores), 0).sum(0)
    count = use.sum(0)
    average = total / np.maximum(count, 1)[..., None]
    groups, confidence = average.argmax(-1), average.max(-1)
    groups[count == 0], confidence[count == 0] = NO_DATA, 0
    return groups, confidence


def percentages(groups):
    """Share of the valid tiles in each group, in percent."""
    valid = groups[groups != NO_DATA]
    return {name: 100 * float((valid == i).mean()) if valid.size else 0.0 for i, name in enumerate(GROUPS)}


def draw_map(image, groups, opacity=0.45):
    """Colour every tile of the image by its group."""
    rows, cols = groups.shape
    base = image.convert("RGB").crop((0, 0, cols * TILE, rows * TILE))
    layer = np.array(base)
    for r, c in np.ndindex(rows, cols):
        if groups[r, c] != NO_DATA:
            layer[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = COLORS[GROUPS[groups[r, c]]]
    return Image.blend(base, Image.fromarray(layer), opacity)


def draw_boxes(image, mask, color=(255, 0, 255), width=4):
    """Outline the tiles where mask is True."""
    out = image.convert("RGB").crop((0, 0, mask.shape[1] * TILE, mask.shape[0] * TILE))
    pen = ImageDraw.Draw(out)
    for r, c in np.argwhere(mask):
        x, y = int(c) * TILE, int(r) * TILE
        pen.rectangle((x, y, x + TILE - 1, y + TILE - 1), outline=color, width=width)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python src/predict.py IMAGE")
    img = Image.open(sys.argv[1])
    grid, conf = LandUseModel().predict(img)
    print(f"{grid.shape[0]} x {grid.shape[1]} tiles, average confidence {conf[grid != NO_DATA].mean():.0%}")
    for group, share in percentages(grid).items():
        print(f"{group:17s}{share:5.1f}%")
    draw_map(img, grid).save("land_use_map.png")
    print("Saved land_use_map.png")
