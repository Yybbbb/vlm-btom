"""Measure the campus lattice, foreground regions and student track from RGB frames."""
from collections import Counter

import numpy as np
from PIL import Image

from vlmbtom.tasks.baker_pictures import shadow_rgb

from ..pictures import components, crop_context


# Shaded black is 26 in the renderer. The cutoff leaves a margin above it.
INTERIOR_THRESHOLD = 50
# Each cell may contain its lit and shaded colour.
SOLID_COLORS = 2
# Add a third-cell margin and enlarge the resulting thumbnail threefold.
CONTEXT_DIVISOR = 3
THUMBNAIL_SIDE = 448
CROP_SCALE = 3
# The tracker compares a central third of the cell and requires half the pixels to match.
PATCH_RADIUS_DIVISOR = 6
MINIMUM_MATCH = 0.5


class PictureError(ValueError):
    """A picture lacks the expected lattice or a unique student match."""


def geometry(image):
    """Return pixel pitch and [width, height] in cells inferred from RGB image.

    Raise PictureError when the margins or footer do not identify a lattice."""
    pixels = np.asarray(image)
    border = pixels[0, 0]
    changed = (pixels != border).any(axis=2)
    footer_rows = np.flatnonzero(changed[:, 0])
    if not len(footer_rows):
        raise PictureError("playback footer not found")
    footer = int(footer_rows[0])
    # The playback band in truck_step is one cell tall on every campus map.
    pitch = image.height - footer
    if image.width % pitch or footer % pitch or min(image.width, footer) < 2 * pitch:
        raise PictureError("playback band does not determine an integral lattice")
    if pixels[:footer].max() <= INTERIOR_THRESHOLD:
        raise PictureError("map interior not found")
    return pitch, [image.width // pitch - 1, footer // pitch - 1]


def bounds(origin, size, height, pitch):
    """Return left, top, right and bottom for origin and size in a height-row map at pixel pitch.

    Raise ValueError for a coordinate or extent with the wrong number of entries."""
    x, y = origin
    w, h = size
    left = x * pitch - pitch // 2
    top = (height + 1 - y - h) * pitch + pitch // 2
    return left, top, left + w * pitch, top + h * pitch


def detect(image, pitch, size):
    """Return origin and size per region of RGB image on a size lattice with pixel pitch.

    Flag a textured region on a nonfloor background. Raise PictureError if a solid
    component cannot represent a rectangle."""
    pixels = np.asarray(image)
    width, height = size
    corners = Counter()
    patches = {}
    for y in range(1, height + 1):
        for x in range(1, width + 1):
            left, top, right, bottom = bounds((x, y), (1, 1), height, pitch)
            patch = pixels[top+1:bottom, left+1:right]
            patches[x, y] = patch
            corners[tuple(patch[1, 1])] += 1
    # The open field has a lit and a shaded intensity, related by the display overlay.
    def shaded(color):
        """Return the RGB tuple for color under the renderer’s half-opacity shadow."""
        return tuple(shadow_rgb(color))

    def prevalence(color):
        """Return lit and shaded corner frequency for color and its brightness tie breaker."""
        return corners[color] + corners[shaded(color)], sum(map(int, color))

    floor = np.array(max(corners, key=prevalence))
    floors = [floor, shaded(floor)]
    solid = {}
    objects = []
    for (x, y), patch in patches.items():
        foreground = ~np.logical_or.reduce([(patch == c).all(axis=2) for c in floors])
        if not foreground.any():
            continue
        if foreground.all() and len(np.unique(patch.reshape(-1, 3), axis=0)) <= SOLID_COLORS:
            color = tuple(patch[1, 1])
            key = max((c for c in corners if color in (c, shaded(c))), key=lambda c: sum(map(int, c)))
            if key not in solid:
                solid[key] = np.zeros((height, width), dtype=bool)
            solid[key][y-1, x-1] = True
        else:
            obj = dict(origin=[x, y], size=[1, 1])
            if foreground[1, 1]:
                obj["on_nonfloor_background"] = True
            objects.append(obj)
    for component in (region for mask in solid.values() for region in components(mask)):
        low = component.min(axis=0)
        extent = component.max(axis=0) - low + 1
        if len(component) != extent.prod():
            raise PictureError("nonrectangular connected solid region")
        objects.append(dict(origin=(low[::-1]+1).tolist(), size=extent[::-1].tolist()))
    return sorted(objects, key=lambda obj: obj["origin"])


def save_candidate_crops(image, objects, height, pitch, directory):
    """Save one context crop per object and return the ordered paths."""
    margin = pitch // CONTEXT_DIVISOR
    crops = []
    for number, obj in enumerate(objects, 1):
        box = bounds(obj["origin"], obj["size"], height, pitch)
        crop, _ = crop_context(image, box, margin)
        crop.thumbnail((THUMBNAIL_SIDE, THUMBNAIL_SIDE))
        target = directory / f"object-{number}.png"
        crop.resize((crop.width*CROP_SCALE, crop.height*CROP_SCALE), Image.Resampling.NEAREST).save(target)
        crops.append(target)
    return crops


def track(frames, names, start, size, pitch):
    """Return the path from start in frames on the size lattice at pixel pitch.

    Raise PictureError with the corresponding entry in names for a missing or tied match."""
    cells = [(x, y) for y in range(1, size[1]+1) for x in range(1, size[0]+1)]
    def patch(frame, cell):
        """Return the central face texture from frame at cell."""
        x, y = cell
        u = x*pitch
        v = (size[1]+1-y)*pitch
        return frame[v-pitch//PATCH_RADIUS_DIVISOR:v+pitch//PATCH_RADIUS_DIVISOR, u-pitch//PATCH_RADIUS_DIVISOR:u+pitch//PATCH_RADIUS_DIVISOR]
    prototype = patch(frames[0], start)
    path = [start]
    for frame, name in zip(frames[1:], names[1:]):
        matches = [float((patch(frame, c) == prototype).all(axis=2).mean()) for c in cells]
        best = max(matches)
        if best < MINIMUM_MATCH or matches.count(best) != 1:
            raise PictureError(f"student not located uniquely in {name}")
        path.append(list(cells[matches.index(best)]))
    return path
