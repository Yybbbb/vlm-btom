"""Baker record validation and the renderer’s rectangle visibility primitive."""
from vlmbtom.tasks.baker import MIN_PATH_CELLS
from .world import occluded as occluded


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
