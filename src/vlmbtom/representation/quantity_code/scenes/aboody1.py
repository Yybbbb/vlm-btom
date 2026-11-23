"""Represent a participant's egg-hunt picture in field-local coordinates."""

from dataclasses import dataclass
from math import dist

from vlmbtom.tasks.aboody import ENTRANCE_NODE, FIELD_HEIGHT, FIELD_WIDTH
from ....scene_reading.aboody1.scene import SIDES, invalid


@dataclass
class Field:
    """Positions of the entrance, eggs and prize in a field."""

    entrance: tuple
    eggs: list
    prize: tuple


@dataclass
class World:
    """Two fields and Sarah's observed choice."""

    left: Field
    right: Field
    chosen: str

    def distance(self, a, b) -> float:
        """Return the Euclidean distance between positions a and b in grid units."""
        return dist(a, b)


WORDS = dict(stimulus="picture", episode="picture", viewing="looking at", view="see")
WORLD_INTERFACE = '''```python
class World:
    """One picture of the egg hunt: a left field and a right field. A position is (x, y) in grid
    steps measured from the field's own entrance, which is at (0, 0); x is the distance from the
    entrance along the fence and y is the distance into the field."""

    left: Field
    right: Field
    chosen: str       # "left" or "right": the field Sarah chose to search

    def distance(self, a, b) -> float:
        """Straight-line distance between two positions of the same field."""

class Field:
    entrance: tuple   # always (0, 0)
    eggs: list        # the positions of all eggs in this field, the prize egg included
    prize: tuple      # the position of the egg that holds the prize
```'''


def interface(scenes):
    """Return the same World interface for every supplied scene."""
    return WORLD_INTERFACE


def world(scene):
    """Return a World for the egg scene or raise ValueError with its validation errors."""
    # Both field grids have 24 horizontal and 18 vertical steps.
    reasons = invalid(scene, {side: (range(FIELD_WIDTH), range(FIELD_HEIGHT)) for side in SIDES})
    if reasons:
        raise ValueError(", ".join(reasons))
    fields = {}
    for side in SIDES:
        raw = scene[side]
        positions = {node: (x, y) for node, x, y in raw["eggs"]}
        if ENTRANCE_NODE in positions or len(positions) != len(raw["eggs"]):
            raise ValueError(f"{side} has a repeated node identifier")
        fields[side] = Field(tuple(raw["entrance"][1:]), list(positions.values()),
                             positions[raw["prize_node"]])
    return World(**fields, chosen=scene["choice"])
