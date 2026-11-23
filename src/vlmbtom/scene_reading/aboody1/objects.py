"""Locate foreground objects and assemble fields from their crop labels."""

import numpy as np

from ..pictures import components
from .scene import ENTRANCE, SIDES

# Colour distance and minimum areas for foreground marks and joined objects.
FOREGROUND_DISTANCE = 78
MIN_COMPONENT_PIXELS = 12
DENSE_CELL_PIXELS = 42
FIELD_INSET_START = 2
FIELD_INSET_END = 1

EGG_LABEL = 'egg'
RING_LABEL = 'ring'
OTHER_LABEL = 'something else'
OBJECT_LABELS = (EGG_LABEL, RING_LABEL, OTHER_LABEL)


def _interior(pixels):
    """Return enclosed (row, column) positions for a component given its pixels."""
    origin = pixels.min(axis=0) - 1
    local = pixels - origin
    empty = np.ones(local.max(axis=0) + 2, dtype=bool)
    empty[tuple(local.T)] = False
    holes = set()
    for region in components(empty):
        if region.min() > 0 and np.all(region.max(axis=0) < np.asarray(empty.shape) - 1):
            holes.update(map(tuple, region + origin))
    return holes


def detect(image, axes):
    """Return foreground objects in field order, sorted by image position within each field."""
    rgb = np.asarray(image)
    objects = []
    for side, (xs, ys) in axes.items():
        x0 = min(xs) + FIELD_INSET_START
        y0 = min(ys) + FIELD_INSET_START
        region = rgb[y0:max(ys) - FIELD_INSET_END, x0:max(xs) - FIELD_INSET_END]
        xdiff = np.arange(x0, x0 + region.shape[1])[:, None] - xs
        ydiff = np.arange(y0, y0 + region.shape[0])[:, None] - ys
        ix = abs(xdiff).argmin(axis=1)
        iy = abs(ydiff).argmin(axis=1)
        columns = np.median(region, axis=0, keepdims=True)
        rows = np.median(region, axis=1, keepdims=True)
        base = np.median(columns, axis=1, keepdims=True)
        backgrounds = (columns, rows, base, columns + rows - base)
        residuals = [np.linalg.norm(region - color, axis=2) for color in backgrounds]
        mask = np.minimum.reduce(residuals) > FOREGROUND_DISTANCE
        field = []
        interiors = []
        for pixels in components(mask):
            if len(pixels) < MIN_COMPONENT_PIXELS:
                continue
            cells = iy[pixels[:, 0]] * len(xs) + ix[pixels[:, 1]]
            ids, counts = np.unique(cells, return_counts=True)
            dense = ids[counts >= DENSE_CELL_PIXELS]
            groups = [pixels]
            interior = _interior(pixels)
            if len(dense) > 1 and not interior:
                groups = [pixels[cells == cell] for cell in ids[counts >= MIN_COMPONENT_PIXELS]]
            for group in groups:
                row, col = np.rint(group.mean(axis=0)).astype(int)
                ymin, xmin = group.min(axis=0)
                ymax, xmax = group.max(axis=0) + 1
                box = [int(xmin+x0), int(ymin+y0), int(xmax+x0), int(ymax+y0)]
                interiors.append(interior)
                field.append(dict(side=side, x=int(ix[col]), y=int(iy[row]),
                                  box=box, u=int(col+x0), v=int(row+y0)))
        ordered = sorted(zip(field, interiors), key=lambda pair: (pair[0]['v'], pair[0]['u']))
        offset = len(objects)
        for obj, interior in ordered:
            obj['closed'] = bool(interior)
            obj['contains'] = [offset + i for i, (other, _) in enumerate(ordered, 1)
                               if other is not obj and (other['v']-y0, other['u']-x0) in interior]
            objects.append(obj)
    return objects


def assemble(reply, objects):
    """Assemble both egg fields and the arrow's choice from the indexed object labels."""
    if not isinstance(reply, dict) or set(reply) != {'labels', 'choice'}:
        raise ValueError('invalid numbered reply schema')
    labels = reply['labels']
    expected = {str(i) for i in range(1, len(objects)+1)}
    if not isinstance(labels, dict) or set(labels) != expected:
        raise ValueError('labels do not cover exactly the numbered candidates')
    scene = dict(choice=reply['choice'])
    for i, label in labels.items():
        if label not in OBJECT_LABELS:
            raise ValueError(f'invalid label for candidate {i}')
    reasons = []
    for side in SIDES:
        members = [(i, obj) for i, obj in enumerate(objects, 1) if obj['side'] == side]
        rings = [obj for i, obj in members if labels[str(i)] == RING_LABEL]
        if len(rings) != 1:
            reasons.append(f'{side} has {len(rings)} rings')
            continue
        eggs = [[i + 1, obj['x'], obj['y']] for i, obj in members if labels[str(i)] == EGG_LABEL]
        enclosed = [i for i in rings[0]['contains'] if labels[str(i)] == EGG_LABEL]
        if len(enclosed) != 1:
            reasons.append(f'{side} ring contains {len(enclosed)} eggs')
            continue
        scene[side] = dict(entrance=list(ENTRANCE), eggs=eggs, prize_node=enclosed[0] + 1)
    if reasons:
        raise ValueError(', '.join(reasons))
    return scene
