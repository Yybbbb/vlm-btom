"""Scene objects and spatial measurements available in all participant tasks."""
from dataclasses import dataclass

import numpy as np


# Tolerance used by the food-truck renderer for contacts on rectangle boundaries.
CONTACT_TOLERANCE = 1e-12


def occluded(observer, x, y, buildings):
    """Return a Boolean mask of rays from observer to targets (x, y) touching buildings.

    Buildings are (column, row, width, height) rectangles. Incompatible target
    array shapes or malformed rectangles raise ValueError.
    """
    ox, oy = observer
    dx = x - ox
    dy = y - oy
    blocked = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=bool)
    for bx, by, width, height in buildings:
        left, bottom = bx - .5, by - .5
        overlaps = ((np.minimum(ox, x) <= left + width) & (np.maximum(ox, x) >= left)
                    & (np.minimum(oy, y) <= bottom + height) & (np.maximum(oy, y) >= bottom))
        cross = (left + width / 2 - ox) * dy - (bottom + height / 2 - oy) * dx
        blocked |= overlaps & (abs(cross) <= width / 2 * abs(dy) + height / 2 * abs(dx) + CONTACT_TOLERANCE)
    return blocked


class RejectedReading(ValueError):
    """The reader explicitly rejected the trial evidence."""


@dataclass(slots=True)
class Thing:
    """Store a kind, successive occupied cell tuples, in record order."""

    kind: str
    track: tuple


def fixed(kind, cells):
    """Return a static thing of kind occupying ordered cells. Noniterable cells raise TypeError."""
    return Thing(kind, (tuple(cells),))


def moving(kind, path):
    """Return a single-cell thing of kind following path in order. Noniterable paths raise TypeError."""
    return Thing(kind, tuple((cell,) for cell in path))


def rectangle(width, height):
    """Return the cells in a width by height grid. Noninteger dimensions raise TypeError."""
    return {(x, y) for x in range(width) for y in range(height)}


@dataclass(slots=True)
class Inventory:
    """Declare the available object kinds and whether each fact varies by step."""

    kinds: tuple
    facts: dict


@dataclass(slots=True)
class World:
    """Store step count, named things, ground and recorded facts for one trial."""

    steps: int
    _things: dict
    walkable: set
    _facts: dict
    _inventory: Inventory

    def names(self, kind=None):
        """List things in record order.

        kind optionally restricts the list to one declared kind.
        Return the matching names.
        Raise ValueError for an undeclared kind.
        """
        if kind is None:
            return list(self._things)
        if kind not in self._inventory.kinds:
            raise ValueError(f"Unknown kind {kind!r}. Task kinds: {list(self._inventory.kinds)}")
        return [name for name, thing in self._things.items() if thing.kind == kind]

    def _thing(self, name):
        """Look up a scene object.

        name is the recorded identifier.
        Return its thing record.
        Unknown names raise KeyError.
        """
        if name not in self._things:
            raise KeyError(f"Unknown name {name!r}. Names: {self.names()}")
        return self._things[name]

    def fact(self, key, step=None):
        """Read an observation.

        key identifies the fact.
        step selects a per-step observation.
        Return the observed scalar.
        Unknown keys raise KeyError.
        Incorrect step scope or type raises TypeError.
        Out-of-range steps raise IndexError.
        """
        if key not in self._facts:
            raise KeyError(f"Unknown fact {key!r}. Facts: {list(self._facts)}")
        if self._inventory.facts[key]:
            if type(step) is not int:
                raise TypeError(f"Fact {key!r} requires an integer step")
            if not 0 <= step < self.steps:
                raise IndexError("step outside scene")
            return self._facts[key][step]
        if step is not None:
            raise TypeError(f"Fact {key!r} has one value per trial. Omit step.")
        return self._facts[key]

    def cell(self, name, step=0):
        """Look up a single occupied cell.

        name identifies the thing. step is its zero-based scene step.
        Return its (column, row) pair.
        Raise ValueError for empty or multiple occupancy.
        Raise KeyError for an unknown name, IndexError for a step outside the scene,
        or TypeError for a noninteger step.
        """
        occupied = self.cells(name, step)
        if len(occupied) != 1:
            raise ValueError(f"{name!r} occupies {len(occupied)} cells at step {step}. Use cells().")
        return occupied[0]

    def cells(self, name, step=0):
        """Look up occupancy in record order.

        name identifies the thing. step is its zero-based scene step.
        Return a tuple of all occupied cells, possibly empty.
        Raise KeyError for an unknown name, IndexError for a step outside the scene,
        or TypeError for a noninteger step.
        """
        if type(step) is not int:
            raise TypeError("step must be an integer")
        if not 0 <= step < self.steps:
            raise IndexError("step outside scene")
        track = self._thing(name).track
        return track[0 if len(track) == 1 else step]
