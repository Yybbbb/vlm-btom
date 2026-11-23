"""Represent the grid and route in a participant's pirate picture."""

from dataclasses import dataclass
from math import dist

from ....scene_reading.aboody2.scene import invalid


@dataclass
class World:
    """Grid dimensions, island and object locations, and the depicted route."""

    width: int
    height: int
    land: list
    beach: tuple
    ship: tuple
    map: tuple
    fetched_map: bool

    def distance(self, a, b) -> float:
        """Return the Euclidean distance between positions a and b in grid units."""
        return dist(a, b)


WORDS = dict(stimulus="picture", episode="picture", viewing="looking at", view="see")
WORLD_INTERFACE = '''```python
class World:
    """One picture: a square grid of sea cells with an island, a pirate ship and a map. A cell is
    (col, row); (0, 0) is the top-left cell, col grows to the right and row grows downward."""

    width: int          # number of columns
    height: int         # number of rows
    land: list          # the island's cells, the beach not included
    beach: tuple        # the island cell where the pirates can land
    ship: tuple         # the ship's cell
    map: tuple          # the cell where the map is
    fetched_map: bool   # whether the route drawn in the picture goes to the map before the island

    def distance(self, a, b) -> float:
        """Straight-line distance between the centres of two cells, in cells."""
```'''


def interface(scenes):
    """Return the same World interface for every supplied scene."""
    return WORLD_INTERFACE


def world(scene):
    """Return a World for the picture scene or raise ValueError with its validation error."""
    if not isinstance(scene, dict) or set(scene) != set(World.__annotations__):
        raise ValueError("expected grid dimensions, land, beach, ship, map and fetched_map")
    width = scene["width"]
    height = scene["height"]
    if type(width) is not int or type(height) is not int or width != height or width < 1:
        raise ValueError("expected positive square grid dimensions")
    land = scene["land"]
    if not isinstance(land, list) or not land:
        raise ValueError("expected a nonempty list of land cells")
    reading = dict(island=[*land, scene["beach"]], beach=scene["beach"],
                   ship=scene["ship"], map=scene["map"], via_map=scene["fetched_map"])
    reason = invalid(reading, (range(width + 1), range(height + 1)))
    if reason:
        raise ValueError(reason)
    return World(width, height, list(map(tuple, land)), tuple(scene["beach"]),
                 tuple(scene["ship"]), tuple(scene["map"]), scene["fetched_map"])
