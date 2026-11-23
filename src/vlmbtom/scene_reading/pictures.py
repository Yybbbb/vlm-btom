"""Find foreground components and crop objects with their surroundings."""

import numpy as np


def components(mask):
    """Yield arrays of adjacent foreground (row, column) pixels in 2D boolean mask. Other dimensions raise ValueError."""
    remaining = set(zip(*np.nonzero(mask)))
    while remaining:
        pixels = [remaining.pop()]
        for y, x in pixels:
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                point = y + dy, x + dx
                if point in remaining:
                    remaining.remove(point)
                    pixels.append(point)
        yield np.asarray(pixels)


def crop_context(image, bounds, margin, square=False):
    """Return a crop of image and its [left, top, right, bottom] bounds padded by margin.

    If square, center the shorter dimension. Malformed bounds raise ValueError.
    """
    left, top, right, bottom = bounds
    width = right - left
    height = bottom - top
    if square:
        side = max(width, height)
        left -= (side - width + 1) // 2
        top -= (side - height + 1) // 2
        right = left + side
        bottom = top + side
    box = [left - margin, top - margin, right + margin, bottom + margin]
    return image.crop(box), box
