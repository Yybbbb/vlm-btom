"""Render object ink and evaluate candidate reconstructions in picture coordinates."""

import numpy as np
from PIL import Image, ImageDraw

from ..comparison import class_error
from .scene import SIDES


FIELD_PALETTE = ((115, 169, 78), (255, 209, 90), (250, 250, 244))
ARROW_ROWS = slice(244, 298)
ARROW_COLUMNS = slice(276, 364)
ARROW_LEFT_X = ARROW_COLUMNS.start
ARROW_RIGHT_X = 386
ARROW_INK_THRESHOLD = 110
EGG_HALF_WIDTH = 4
EGG_HALF_HEIGHT = 5
RING_RADIUS = 12
RING_STROKE = 2


class Reconstruction:
    """Compare redrawn objects with the observed ink in the two fields and arrow corridor."""

    def __init__(self, image, axes, arrow_example):
        """Classify image inside axes and load arrow stamps from arrow_example. Return None. Image I/O raises OSError."""
        self.axes = axes
        rgb = np.asarray(image, dtype=np.int32)
        self.target = np.zeros(rgb.shape[:2], dtype=np.uint8)
        palette = np.array(FIELD_PALETTE)
        for xs, ys in axes.values():
            region = np.s_[min(ys):max(ys)+1, min(xs):max(xs)+1]
            distances = ((rgb[region][:, :, None] - palette) ** 2).sum(axis=-1)
            self.target[region] = distances.argmin(axis=-1)
        self.arrows = {}
        with Image.open(arrow_example) as example:
            crop = np.asarray(example.convert('L'))[ARROW_ROWS, ARROW_COLUMNS]
        stamp_width = ARROW_COLUMNS.stop - ARROW_COLUMNS.start
        for side, start, stamp in [('left', ARROW_LEFT_X, crop), ('right', ARROW_RIGHT_X, crop[:, ::-1])]:
            region = np.s_[ARROW_ROWS, start:start + stamp_width]
            self.target[region] = 3 * (rgb[region].mean(axis=-1) < ARROW_INK_THRESHOLD)
            self.arrows[side] = (region, 3 * (stamp < ARROW_INK_THRESHOLD))

    def render(self, scene):
        """Rasterize scene as background, egg, ring and arrow class IDs. Missing keys raise KeyError and cells outside axes raise IndexError."""
        h, w = self.target.shape
        canvas = Image.new('L', (w, h))
        draw = ImageDraw.Draw(canvas)
        for side in SIDES:
            xs, ys = self.axes[side]
            field = scene[side]
            for _, x, y in field['eggs']:
                u, v = xs[x], ys[y]
                draw.ellipse((u-EGG_HALF_WIDTH, v-EGG_HALF_HEIGHT, u+EGG_HALF_WIDTH, v+EGG_HALF_HEIGHT), fill=1)
            prize = next(egg for egg in field['eggs'] if egg[0] == field['prize_node'])
            u, v = xs[prize[1]], ys[prize[2]]
            draw.ellipse((u-RING_RADIUS, v-RING_RADIUS, u+RING_RADIUS, v+RING_RADIUS), outline=2, width=RING_STROKE)
        result = np.array(canvas)
        region, stamp = self.arrows[scene['choice']]
        result[region] = stamp
        return result

    def error(self, scene):
        """Return ink disagreement for scene against the target. Propagate render errors for invalid scenes."""
        predicted = self.render(scene)
        return class_error(self.target, predicted)
