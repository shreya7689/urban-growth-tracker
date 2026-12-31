"""Follow one place through several years."""
import numpy as np
from PIL import Image

from src.predict import GROUPS, NO_DATA, TILE, percentages

BUILT_UP = GROUPS.index("Built-up")
WATER = GROUPS.index("Water")
ALREADY = (120, 120, 120)
LIGHT, DARK = np.array([255, 214, 150]), np.array([140, 30, 10])    # one hue, light (early) to dark (late)


def first_built_year(grids, years):
    """For each tile, the year from which it is built-up in every later image too.

    0 means it never became built-up for good. Asking for every later image
    removes most one-off mistakes.
    """
    built = np.stack([grid == BUILT_UP for grid in grids])
    stays = np.flip(np.logical_and.accumulate(np.flip(built, 0), 0), 0)
    result = np.zeros(grids[0].shape, int)
    for i in range(len(years) - 1, -1, -1):
        result[stays[i]] = years[i]
    return result


def year_colors(years):
    """The first year is grey (already built-up); later years go from light to dark."""
    later = years[1:]
    colors = {years[0]: ALREADY}
    for i, year in enumerate(later):
        part = i / max(len(later) - 1, 1)
        colors[year] = tuple(int(v) for v in LIGHT + (DARK - LIGHT) * part)
    return colors


def draw_years(image, built_year, colors, opacity=0.65):
    rows, cols = built_year.shape
    base = image.convert("RGB").crop((0, 0, cols * TILE, rows * TILE))
    layer = np.array(base)
    for r, c in np.argwhere(built_year > 0):
        layer[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = colors[int(built_year[r, c])]
    return Image.blend(base, Image.fromarray(layer), opacity)


def suspicious(years, results, hazes):
    """Reasons to distrust a year. Returns {year: reason}."""
    shares = [percentages(grid) for grid, _ in results]
    usual_water = np.median([s["Water"] for s in shares])
    usual_haze = np.median(hazes)
    notes = {}
    for i, year in enumerate(years):
        grid, confidence = results[i]
        reasons = []
        if shares[i]["Water"] > usual_water + 8:
            reasons.append("far more water than in other years")
        if hazes[i] > usual_haze + 0.08:
            reasons.append("hazier than other years")
        # If the year before is already doubtful, the fall is probably its fault.
        if i and years[i - 1] not in notes and shares[i]["Built-up"] < shares[i - 1]["Built-up"] - 5:
            reasons.append("built-up area fell, which is unlikely")
        if confidence[grid != NO_DATA].mean() < 0.75:
            reasons.append("the model was often unsure")
        if reasons:
            notes[year] = ", ".join(reasons)
    return notes
