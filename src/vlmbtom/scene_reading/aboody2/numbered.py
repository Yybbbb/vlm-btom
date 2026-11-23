"""Detect and number regions of similar foreground fill in pirate pictures."""

import numpy as np
from PIL import ImageDraw, ImageFont

from .grid import CELL_INSET_END, CELL_INSET_START
from .scene import neighbors

# Ask for a category for each numbered region and whether the route visits the map.
PROMPT = (
    "Each number beside a region identifies that region. Classify each numbered region as "
    "island land, the beach, the pirate ship, the map, or something else. Land is brown, "
    "the beach is pale, the ship is a star, and the map is a green square. Does the dashed "
    "sailing route go to the map before the island? Reply with a JSON object containing "
    "labels (an array of the exact category names in number order starting with 1) and "
    "via_map (true or false)."
)


SEA_CONTRAST = 48
MIN_FOREGROUND_FRACTION = 1 / 4
REGION_COLOR_DISTANCE = 24
LABEL_SIZE = 16
POINTER_WIDTH = 2
LABEL_STROKE_WIDTH = 1


def display(image, axes):
    """Return numbered RGB copy of image and ordered cell regions using detected grid axes."""
    xs, ys = axes
    rgb = np.asarray(image, dtype=int)
    sea = np.median(rgb.reshape(-1, 3), axis=0)
    fills = {}
    empty = []
    for y, (top, bottom) in enumerate(zip(ys, ys[1:])):
        for x, (left, right) in enumerate(zip(xs, xs[1:])):
            patch = rgb[top+CELL_INSET_START:bottom-CELL_INSET_END, left+CELL_INSET_START:right-CELL_INSET_END].reshape(-1, 3)
            foreground = patch[np.abs(patch-sea).max(axis=1) > SEA_CONTRAST]
            if len(foreground) >= len(patch) * MIN_FOREGROUND_FRACTION:
                fills[x, y] = np.median(foreground, axis=0)
            elif len(foreground) == 0:
                empty.append((x, y))
    regions = []
    while fills:
        first = next(iter(fills))
        pending = [first]
        color = fills.pop(first)
        region = []
        while pending:
            cell = pending.pop()
            region.append(cell)
            for neighbor in neighbors(cell):
                if neighbor in fills and np.max(np.abs(fills[neighbor]-color)) <= REGION_COLOR_DISTANCE:
                    pending.append(neighbor)
                    del fills[neighbor]
        regions.append(region)
    shown = image.copy()
    draw = ImageDraw.Draw(shown)
    font = ImageFont.load_default(size=LABEL_SIZE)
    for number, region in enumerate(regions, 1):
        distances = [
            min((x-u)**2 + (y-v)**2 for u, v in region) for x, y in empty
        ]
        x, y = empty.pop(distances.index(min(distances)))
        center = ((xs[x]+xs[x+1])//2, (ys[y]+ys[y+1])//2)
        # Draw a short pointer ending on the boundary of the numbered region.
        u, v = min(region, key=lambda cell: (x-cell[0])**2 + (y-cell[1])**2)
        tip = tuple(int(np.clip(c, axis[i], axis[i+1])) for c, axis, i in zip(center, axes, (u, v)))
        draw.line((center, tip), fill="black", width=POINTER_WIDTH)
        draw.text(center, str(number), anchor="mm", fill="black", stroke_fill="white", stroke_width=LABEL_STROKE_WIDTH, font=font)
    return shown, regions


def assemble(reply, regions):
    """Decode reply for ordered regions. Return island, ship, map, beach and via_map. Invalid labels raise ValueError."""
    if not isinstance(reply, dict) or set(reply) != {"labels", "via_map"}:
        raise ValueError("invalid numbered reply fields")
    labels = reply["labels"]
    if not isinstance(labels, list) or len(labels) != len(regions):
        raise ValueError("expected one label per number")
    scene = dict(island=[], via_map=reply["via_map"])
    singles = {"the beach": "beach", "the pirate ship": "ship", "the map": "map"}
    for label, region in zip(labels, regions):
        if label not in (*singles, "island land", "something else"):
            raise ValueError("unknown region label")
        if label in ("island land", "the beach"):
            scene["island"].extend(map(list, region))
        if label in singles:
            key = singles[label]
            if key in scene or len(region) != 1:
                raise ValueError(f"multiple {key} cells")
            scene[key] = list(region[0])
    for key in singles.values():
        if key not in scene:
            raise ValueError(f"missing {key}")
    return scene
