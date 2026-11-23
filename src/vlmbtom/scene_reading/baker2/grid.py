"""Measure outlined hall cells and label empty space inside each cell."""

import numpy as np
from PIL import ImageDraw, ImageFont


# Long outline strokes span most of at least one of the six columns or five rows.
MIN_AXIS_FRACTION = 1 / 9
# Probe inside the three-pixel outline to distinguish a cell from its neighbour.
OUTLINE_INSET = 1
# Exclude the outer sixth of each side to avoid perpendicular corner strokes.
CORNER_DIVISOR = 6

# Place cell numbers in blank patches within the hall's outlined cells.
LABEL_SIZE = 22
LABEL_MARGIN = 6
LABEL_HEIGHT = 23
LABEL_WIDTH = 30
# Step and right inset match the three-pixel cell outlines.
OUTLINE_WIDTH = 3


def boundaries(ink, axis):
    """Return grid lines from long black strokes in boolean ink projected along axis. Raise ValueError for irregular or missing lines."""
    indices = np.flatnonzero(ink.sum(axis=axis) > ink.shape[axis] * MIN_AXIS_FRACTION)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    if len(groups) < 3:
        raise ValueError(f"insufficient grid lines on axis {axis}, found stroke pixels {indices.tolist()}")
    lines = [int(np.median(group)) for group in groups]
    lines[0] = int(groups[0][0])
    lines[-1] = int(groups[-1][-1])
    if len(set(np.diff(lines))) != 1:
        raise ValueError(f"irregular grid spacing on axis {axis}, found lines {lines}")
    return lines


def locate(image):
    """Measure RGB image and return (x/y lines, layout) with cell_coordinates,
    corridor, hallways and cart_spots. Raise ValueError for invalid axes or hall geometry."""
    ink = (np.asarray(image) == 0).all(axis=2)
    xs, ys = (boundaries(ink, axis) for axis in (0, 1))
    coords = {}
    for row, (top, bottom) in enumerate(zip(ys, ys[1:])):
        for col, (left, right) in enumerate(zip(xs, xs[1:])):
            margin = (right - left) // CORNER_DIVISOR
            # Each side retains black outline between the renderer's spaced return strokes.
            horizontal = ink[top+OUTLINE_INSET, left+margin:right-margin]
            vertical = ink[top+margin:bottom-margin, left+OUTLINE_INSET]
            if horizontal.any() and vertical.any():
                coords[str(len(coords)+1)] = [col, row]
    rows = [y for x, y in coords.values()]
    problem = f"expected one corridor and three hallways, found cells {list(coords.values())}"
    if not rows:
        raise ValueError(problem)
    middle = max(rows, key=rows.count)
    corridor = [int(i) for i, (x, y) in coords.items() if y == middle]
    south = sorted({x for x, y in coords.values() if y > middle})
    columns = [x for x, y in coords.values() if y == middle]
    north = {x for x, y in coords.values() if y < middle}
    if (len(south) != 2 or len(north) != 1 or columns != list(range(min(columns), max(columns)+1))
            or not (north | set(south)).issubset(columns)):
        raise ValueError(problem)
    southern_names = dict(zip(south, ("west", "east")))
    halls = {"north": [], "west": [], "east": []}
    for i, (x, y) in coords.items():
        if y < middle:
            halls["north"].insert(0, int(i))
        if y > middle:
            halls[southern_names[x]].append(int(i))
    for name, hallway in halls.items():
        step = -1 if name == "north" else 1
        if any(coords[str(cell)][1] != middle + step * i for i, cell in enumerate(hallway, 1)):
            raise ValueError(problem)
    return (xs, ys), dict(cell_coordinates=coords, corridor=corridor, hallways=halls,
                          cart_spots={k: v[-1] for k, v in halls.items()})


def labelled(image, axes, coords):
    """Return image with coords IDs on blank patches inside pixel axes.
    Raise ValueError if a label cannot fit."""
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    font = ImageFont.load_default(size=LABEL_SIZE)
    xs, ys = axes
    for label, (x, y) in coords.items():
        placed = False
        for v in range(ys[y]+LABEL_MARGIN, ys[y+1]-LABEL_HEIGHT, OUTLINE_WIDTH):
            for u in range(xs[x]+LABEL_MARGIN, xs[x+1]-LABEL_WIDTH, OUTLINE_WIDTH):
                box = draw.textbbox((u, v), label, font=font)
                if box[2] < xs[x+1]-OUTLINE_WIDTH and np.all(np.asarray(image.crop(box)) == 255):
                    draw.text((u, v), label, fill="black", font=font)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            raise ValueError(f"no blank label position in cell {label}")
    return marked
