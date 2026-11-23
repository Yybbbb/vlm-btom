"""Compare a schematic object rendering with observed object-coloured pixels."""

import math
import numpy as np
from PIL import Image, ImageDraw
from ..comparison import class_error
from .palette import OBJECT_COLORS, OBJECT_COLOR_TOLERANCE


STAR_TIPS = 5
STAR_PHASE = 0.5
STAR_OUTER_RADIUS = 0.45
STAR_INNER_RADIUS = 0.19
FILL_INSET = 1


class Reconstruction:
    """Evaluate categorical pixel disagreement on the union of object masks."""

    def __init__(self, image, axes):
        """Store axes and classify RGB image by object fill colour. Return None. Image conversion errors propagate."""
        self.axes = axes
        rgb = np.asarray(image.convert("RGB"), dtype=int)
        self.observed = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for code, color in enumerate(OBJECT_COLORS.values(), 1):
            self.observed[abs(rgb-color).max(axis=2) <= OBJECT_COLOR_TOLERANCE] = code

    def draw(self, scene):
        """Draw scene as a class-index raster of fills and a ship star. Missing fields raise KeyError."""
        xs, ys = self.axes
        height, width = self.observed.shape
        canvas = Image.new("L", (width, height))
        pen = ImageDraw.Draw(canvas)
        objects = [(cell, 1) for cell in scene["island"]]
        objects.extend((scene[key], code) for key, code in (("beach",2),("ship",3),("map",4)))
        for (x, y), code in objects:
            l, r = xs[x:x+2]
            t, b = ys[y:y+2]
            if code == 3:
                points = []
                for i in range(2 * STAR_TIPS):
                    angle = math.pi * (i / STAR_TIPS - STAR_PHASE)
                    radius = STAR_OUTER_RADIUS if i % 2 == 0 else STAR_INNER_RADIUS
                    points.append(((l+r)/2+(r-l)*radius*math.cos(angle), (t+b)/2+(b-t)*radius*math.sin(angle)))
                pen.polygon(points, fill=code)
            else:
                pen.rectangle((l+FILL_INSET, t+FILL_INSET, r-FILL_INSET, b-FILL_INSET), fill=code)
        return np.asarray(canvas)

    def error(self, scene):
        """Return the disagreement fraction for scene on observed and drawn ink. Propagate drawing errors."""
        drawn = self.draw(scene)
        return class_error(self.observed, drawn)
