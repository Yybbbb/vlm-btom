"""Square-cell geometry for the Baker quantity worlds."""
from collections import deque

import numpy as np

from vlmbtom.tasks.baker import MIN_PATH_CELLS


def distance(cells, start, target):
    """Return shortest orthogonal distance from start to target within cells, or None."""
    remaining = set(cells)
    if start not in remaining or target not in remaining:
        return None
    queue = deque([(start, 0)])
    remaining.remove(start)
    while queue:
        (x, y), steps = queue.popleft()
        if (x, y) == target:
            return steps
        for neighbor in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
            if neighbor in remaining:
                remaining.remove(neighbor)
                queue.append((neighbor, steps + 1))
    return None


def pair(value):
    """Return value as a pair of integer coordinates or raise ValueError."""
    if not isinstance(value, (tuple, list)) or len(value) != 2 or any(type(n) is not int for n in value):
        raise ValueError("expected two integer coordinates")
    return tuple(value)


def check_path(path, cells, allow_pause):
    """Validate path membership in cells and cardinal moves, permitting repeats if allow_pause."""
    if len(path) < MIN_PATH_CELLS or not set(path) <= cells:
        raise ValueError("path requires at least two positions within the walkable cells")
    for (x, y), (u, v) in zip(path, path[1:]):
        steps = abs(x-u) + abs(y-v)
        if steps > 1 or (steps == 0 and not allow_pause):
            raise ValueError("invalid step in path")


def occluded(observer, x, y, buildings):
    """Return blockage from observer to points (x, y) by closed building rectangles."""
    ox, oy = observer
    dx = x - ox
    dy = y - oy
    blocked = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=bool)
    for bx, by, width, height in buildings:
        left, bottom = bx - .5, by - .5
        overlaps = ((np.minimum(ox, x) <= left + width) & (np.maximum(ox, x) >= left)
                    & (np.minimum(oy, y) <= bottom + height) & (np.maximum(oy, y) >= bottom))
        cross = (left + width / 2 - ox) * dy - (bottom + height / 2 - oy) * dx
        blocked |= overlaps & (abs(cross) <= width / 2 * abs(dy) + height / 2 * abs(dx) + 1e-12)
    return blocked
