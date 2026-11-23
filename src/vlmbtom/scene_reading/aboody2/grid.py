"""Detect sea-grid boundaries in participant pictures."""

import numpy as np


# Detect narrow dark-blue strokes with regular spacing.
GRID_BLUE_LIMIT = 186
GRID_MAX_STROKE_WIDTH = 3
GRID_MIN_INTERVALS = 2
GRID_MAX_GAP_DEVIATION = 2

# Exclude the sea-grid stroke when sampling colour inside a cell.
CELL_INSET_START = 2
CELL_INSET_END = 1


def boundaries(image):
    """Return column and row boundaries from RGB image. Irregular or missing grid lines raise ValueError."""
    blue = np.asarray(image.convert("RGB"))[:, :, 2]
    axes = []
    for axis in (0, 1):
        profile = np.median(blue, axis=axis)
        dark = np.flatnonzero(profile < GRID_BLUE_LIMIT)
        runs = np.split(dark, np.flatnonzero(np.diff(dark) > 1) + 1)
        lines = [int(run[np.argmin(profile[run])]) for run in runs if 0 < len(run) <= GRID_MAX_STROKE_WIDTH]
        gaps = np.diff(lines)
        if len(gaps) < GRID_MIN_INTERVALS or max(abs(gaps - np.median(gaps))) > GRID_MAX_GAP_DEVIATION:
            raise ValueError("irregular or missing sea grid")
        axes.append(lines)
    return axes
