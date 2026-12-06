"""Measure independent reference positions and route geometry directly from participant pixels."""

from functools import cache
from vlmbtom.config import ROOT
from vlmbtom.tasks.aboody import load

import numpy as np
from PIL import Image

from .grid import CELL_INSET_END, CELL_INSET_START, boundaries
from .palette import OBJECT_COLORS, OBJECT_COLOR_TOLERANCE


# The two trials whose direct routes supply the dash template.
DIRECT_ROUTE_TRIAL_IDS = ("trial_36_20_0X", "trial_12_20_0X")
MIN_OBJECT_FILL = 0.07
DASH_COLOR = (255, 217, 102)
DASH_COLOR_TOLERANCE = 20
ROUTE_DECIMALS = 6


@cache
def _direct_template():
    """Return dash coordinates shared by the two direct-route pictures. Missing references raise FileNotFoundError and different patterns raise ValueError."""
    trials = {trial["id"]: trial["images"] for trial in load("aboody2")["trials"]}
    templates = []
    for ident in DIRECT_ROUTE_TRIAL_IDS:
        if ident not in trials:
            raise FileNotFoundError(f"Missing pirate direct-route calibration trial: {ident}")
        path, = trials[ident]
        try:
            with Image.open(ROOT / path) as image:
                _, points = measure_geometry(image, boundaries(image))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Missing pirate direct-route calibration image for {ident}: {ROOT / path}"
            ) from exc
        templates.append(points)
    return shared_template(templates)


def shared_template(templates):
    if not np.array_equal(*templates):
        raise ValueError("the direct-route pictures have different dash coordinates")
    return templates[0]


def measure_geometry(image, axes):
    """Return object cells and unique ship-relative dash positions from image within grid axes."""
    rgb = np.asarray(image.convert("RGB"), dtype=int)
    scene = {"island": []}
    xs, ys = axes
    for y, (t, b) in enumerate(zip(ys, ys[1:])):
        for x, (l, r) in enumerate(zip(xs, xs[1:])):
            patch = rgb[t+CELL_INSET_START:b-CELL_INSET_END, l+CELL_INSET_START:r-CELL_INSET_END]
            for key, color in OBJECT_COLORS.items():
                if (abs(patch-color).max(axis=2) <= OBJECT_COLOR_TOLERANCE).mean() < MIN_OBJECT_FILL:
                    continue
                if key in ("island", "beach"):
                    scene["island"].append([x, y])
                if key != "island":
                    if key in scene:
                        raise ValueError(f"multiple {key} cells")
                    scene[key] = [x, y]
    dash = abs(rgb - DASH_COLOR).max(axis=2) < DASH_COLOR_TOLERANCE
    inside = np.zeros_like(dash)
    inside[ys[0]:ys[-1]+1, xs[0]:xs[-1]+1] = True
    centers = []
    for key in ("ship", "map", "beach"):
        x, y = scene[key]
        left, right = xs[x:x+2]
        top, bottom = ys[y:y+2]
        inside[top:bottom+1, left:right+1] = False
        centers.append(np.array([(left + right) / 2, (top + bottom) / 2]))
    rows, cols = np.nonzero(dash & inside)
    if not len(rows):
        raise ValueError("no route pixels between object cells")
    points = np.column_stack((cols, rows))
    ship, _, beach = centers
    direction = beach - ship
    length = np.linalg.norm(direction)
    if length == 0:
        raise ValueError("ship and beach have the same center")
    axis = direction / length
    offset = points - ship
    along = offset @ axis
    across = abs(offset @ np.array([-axis[1], axis[0]]))
    # Rounded to ROUTE_DECIMALS pixels: projections onto routes of different directions differ by floating-point
    # rounding (about 1e-14), which would make equal dash patterns compare unequal.
    return scene, np.unique(np.round(np.column_stack((along, across)), ROUTE_DECIMALS) + 0.0, axis=0)


def measure(image, axes):
    """Measure image within axes. Return island, ship, beach, map and via_map. Missing objects raise KeyError and invalid routes raise ValueError."""
    scene, points = measure_geometry(image, axes)
    scene["via_map"] = not np.array_equal(points, _direct_template())
    return scene
