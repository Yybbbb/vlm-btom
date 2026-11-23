"""Locate the egg fields using their repeated grid lines."""

import numpy as np

from vlmbtom.tasks.aboody import CELL_PITCH, FIELD_HEIGHT, FIELD_WIDTH, LEFT_INNER_X, RIGHT_INNER_X


# Approximate line positions and spacing used to find each field's grid.
BOTTOM_Y = 238
COLUMN_SCAN_BAND = slice(42, 232)
PEAK_RADIUS = 3
MIN_LINE_CONTRAST = 10


def _axis(profile, start, step, count):
    """Return count + 1 lines fitted to profile near start at spacing step. Weak contrast raises ValueError."""
    indices = np.arange(1, count)
    peaks = []
    for i in indices:
        center = round(start + step * i)
        window = profile[center - PEAK_RADIUS:center + PEAK_RADIUS + 1]
        if np.ptp(window) < MIN_LINE_CONTRAST:
            raise ValueError("grid line has insufficient contrast")
        peaks.append(center - PEAK_RADIUS + np.argmin(window))
    slope, origin = np.polyfit(indices, peaks, 1)
    return np.rint(origin + slope * np.arange(count + 1)).astype(int).tolist()


def locate(image):
    """Return left and right (x, y) axis lists for RGB image. Weak grid contrast raises ValueError."""
    green = np.asarray(image)[:, :, 1]
    axes = {}
    for side, start, step in [('left', LEFT_INNER_X, -CELL_PITCH), ('right', RIGHT_INNER_X, CELL_PITCH)]:
        x = _axis(np.median(green[COLUMN_SCAN_BAND], axis=0), start, step, FIELD_WIDTH - 1)
        inner = sorted([x[1], x[-2]])
        y = _axis(np.median(green[:, inner[0]:inner[1]], axis=1), BOTTOM_Y, -CELL_PITCH, FIELD_HEIGHT - 1)
        axes[side] = (x, y)
    return axes
