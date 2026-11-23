"""Validate cell geometry and compute picture-level trip lengths."""

from math import dist

# Island cells share horizontal or vertical edges.
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def neighbors(cell):
    """Yield the four edge-adjacent cells of an integer coordinate."""
    for dx, dy in DIRECTIONS:
        yield cell[0] + dx, cell[1] + dy


def invalid(scene, axes):
    """Check scene against axes and return the first violation or None. Malformed axes raise ValueError."""
    if not isinstance(scene, dict) or set(scene) != {"beach", "map", "ship", "island", "via_map"}:
        return "invalid fields"
    if type(scene["via_map"]) is not bool or not isinstance(scene["island"], list):
        return "invalid field type"
    cells = scene["island"] + [scene[k] for k in ("beach", "ship", "map")]
    if any(not isinstance(c, list) or len(c) != 2 or any(type(i) is not int for i in c) for c in cells):
        return "invalid coordinate"
    if any(not (0 <= x < len(axes[0])-1 and 0 <= y < len(axes[1])-1) for x, y in cells):
        return "outside grid"
    island = set(map(tuple, scene["island"]))
    if len(island) != len(scene["island"]):
        return "duplicate island cell"
    beach, ship, chart = (tuple(scene[k]) for k in ("beach", "ship", "map"))
    if beach not in island or all(n in island for n in neighbors(beach)):
        return "beach off island edge"
    if ship == chart or ship in island or chart in island:
        return "overlapping objects"
    seen = {beach}
    todo = [beach]
    while todo:
        new = island.intersection(neighbors(todo.pop())) - seen
        seen.update(new)
        todo.extend(new)
    if seen != island:
        return "disconnected island"
    return None


def quantities(scene):
    """Return brown area, direct and map-first sailing lengths and choice for scene. Missing fields raise KeyError."""
    ship, beach, chart = (scene[k] for k in ("ship", "beach", "map"))
    return [len(scene["island"])-1, dist(ship, beach), dist(ship, chart)+dist(chart, beach), int(scene["via_map"])]
