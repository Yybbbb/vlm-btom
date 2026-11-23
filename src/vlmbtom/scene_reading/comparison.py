"""Compare observed pixels with a reconstructed picture."""

import numpy as np
from PIL import Image, ImageChops


def class_error(source, drawing):
    """Return the disagreement fraction on the union of source and drawing ink. Incompatible shapes raise ValueError."""
    return float(np.count_nonzero(drawing != source) / np.count_nonzero(drawing | source))


def rgb_error(source, drawing):
    """Return normalized RGB mean squared difference for source and drawing.

    Array inputs retain floating-point reduction order. PIL images use integer
    histograms over the changed region. Incompatible shapes or modes raise ValueError.
    """
    if not isinstance(source, Image.Image):
        residual = (np.asarray(source, dtype=float) - np.asarray(drawing)) / 255
        return float(np.mean(residual ** 2))
    difference = ImageChops.difference(source, drawing)
    box = difference.getbbox()
    if box is None:
        return 0.0
    histogram = difference.crop(box).histogram()
    squared = sum(count * (index % 256) ** 2 for index, count in enumerate(histogram))
    return squared / (source.width * source.height * 3 * 255 ** 2)
