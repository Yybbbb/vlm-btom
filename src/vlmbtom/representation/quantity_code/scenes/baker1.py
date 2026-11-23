"""Expose campus animation observations to generated quantity functions."""
from dataclasses import dataclass

from vlmbtom.tasks.baker import CUISINES, PARKING_SPOTS
from ...world import occluded
from .baker_geometry import check_path, distance, pair

WORDS = dict(stimulus="animation", episode="animation", viewing="watching", view="watch")
WORLD_INTERFACE = '''```python
class World:
    """One animation of the food-truck scenario, on a map of square cells. A cell is (x, y);
    (1, 1) is the bottom-left cell, x grows to the right and y grows upward. Step 0 is the first
    picture; each later step is the next picture."""

    width: int        # number of columns
    height: int       # number of rows
    buildings: list   # each building is (x, y, w, h): it covers the cells x .. x+w-1 by y .. y+h-1; buildings block movement and sight
    spots: list       # the cells of the parking spots
    trucks: dict      # trucks[cell] is "Korean", "Lebanese" or "Mexican" for each parking spot with a truck; a spot without a truck is not in the dict
    path: list        # path[t] is the student's cell at step t
    eating: bool      # whether the last picture shows the student eating at a truck

    def sees(self, t, cell) -> bool:
        """Whether `cell` is in the student's line of sight at step t."""

    def distance(self, start, target) -> int | None:
        """The number of steps on a shortest path between two cells, moving one cell up, down,
        left or right at a time and not through buildings; None if there is no path."""
```'''


def interface(scenes):
    """Return the fixed food-truck interface shared by all scenes."""
    return WORLD_INTERFACE


def _walkable(width, height, buildings):
    """Return cells inside width by height excluding buildings."""
    cells = {(x, y) for x in range(1, width+1) for y in range(1, height+1)}
    for x, y, w, h in buildings:
        if min(x, y, w, h) < 1 or x+w-1 > width or y+h-1 > height:
            raise ValueError("building outside map or empty")
        cells.difference_update((i, j) for i in range(x, x+w) for j in range(y, y+h))
    return cells


@dataclass(slots=True)
class World:
    """Store the map and successive pictures of one animation."""

    width: int
    height: int
    buildings: list
    spots: list
    trucks: dict
    path: list
    eating: bool

    def sees(self, t, cell):
        """Return visibility of cell from the student at step t."""
        x, y = cell
        if not 0 <= t < len(self.path):
            raise ValueError("step outside animation")
        return 1 <= x <= self.width and 1 <= y <= self.height and not occluded(self.path[t], x, y, self.buildings)

    def distance(self, start, target):
        """Return shortest walkable distance from start to target, or None."""
        return distance(_walkable(self.width, self.height, self.buildings), start, target)


def world(scene):
    """Return the World encoded by scene or raise ValueError for unusable data."""
    try:
        width, height = pair(scene["size"])
        buildings = [pair(b["origin"]) + pair(b["size"]) for b in scene["buildings"]]
        cells = _walkable(width, height, buildings)
        spots = [pair(p) for p in scene["parking_spots"]]
        if len(set(spots)) != PARKING_SPOTS or len(spots) != PARKING_SPOTS or not set(spots) <= cells:
            raise ValueError("expected two distinct walkable parking spots")
        trucks = {}
        for truck in scene["trucks"]:
            cuisine = truck["cuisine"]
            if cuisine not in CUISINES:
                raise ValueError("unknown truck cuisine")
            if truck["cell"] is not None:
                pos = pair(truck["cell"])
                if pos not in spots or pos in trucks:
                    raise ValueError("truck requires a distinct parking spot")
                trucks[pos] = cuisine
        path = [pair(p) for p in scene["path"]]
        check_path(path, cells, allow_pause=True)
        return World(width, height, buildings, spots, trucks, path, path[-1] in trucks)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed food-truck scene: {exc}") from exc
