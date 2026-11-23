"""Expose Wu episode observations to generated quantity functions."""

import json
from collections import deque
from collections.abc import Set
from dataclasses import dataclass


@dataclass
class World:
    """Grid, identities, tracks and visible panel state for one Wu episode."""

    width: int
    height: int
    n_frames: int
    star: tuple
    red: list
    blue: list
    boxes: list
    walls: Set

    held: list
    time_left: list
    result: str

    @classmethod
    def from_scene(cls, scene):
        """Build an episode from scene geometry and ordered frame records."""
        frames = scene["frames"]
        red = [tuple(frame["red"]) for frame in frames]
        blue = [tuple(frame["blue"]) for frame in frames]
        box_positions = [
            [tuple(track[index]) for track in scene["box_tracks"]]
            for index in range(len(frames))
        ]
        walls = frozenset(frozenset(map(tuple, wall)) for wall in scene["walls"])
        held, times = [], []
        for boxes, frame in zip(box_positions, scene["display"], strict=True):
            if set(boxes) != set(map(tuple, frame["boxes"])):
                raise ValueError("display boxes disagree with tracks")
            held_cells = frame["held"]
            if len(held_cells) > 1:
                raise ValueError("multiple held boxes")
            if frame["time_left"] is None:
                raise ValueError("missing display time")
            held.append(boxes.index(tuple(held_cells[0])) if held_cells else None)
            times.append(frame["time_left"])
        result = scene["display"][-1]["result"]
        if not result:
            raise ValueError("missing terminal result")
        tracks = [red, blue, box_positions, held, times]
        if len(times) >= 2 and all(track[-1] == track[-2] for track in tracks):
            for track in tracks:
                track.pop()
        return cls(
            scene["grid"]["width"],
            scene["grid"]["height"],
            len(times),
            tuple(scene["goal"]),
            red,
            blue,
            box_positions,
            walls,
            held,
            times,
            result,
        )

    def _cell(self, cell):
        """Return cell as a coordinate pair after checking the grid bounds."""
        column, row = cell
        if not (0 <= column < self.width and 0 <= row < self.height):
            raise ValueError(f"cell outside grid: {cell}")
        return column, row

    def neighbors(self, cell, blocked=()):
        """Return cells adjacent to cell after excluding walls and blocked positions."""
        column, row = self._cell(cell)
        blocked = set(map(tuple, blocked))
        return [
            neighbor
            for neighbor in ((column, row - 1), (column, row + 1), (column - 1, row), (column + 1, row))
            if 0 <= neighbor[0] < self.width
            and 0 <= neighbor[1] < self.height
            and {(column, row), neighbor} not in self.walls
            and neighbor not in blocked
        ]

    def shortest_path(self, start, target, blocked=()):
        """Return a shortest path from start to target avoiding blocked cells, or None."""
        start, target = self._cell(start), self._cell(target)
        blocked = set(map(tuple, blocked))
        parent = {start: None}
        queue = deque([start])
        while queue:
            cell = queue.popleft()
            if cell == target:
                path = []
                while cell is not None:
                    path.append(cell)
                    cell = parent[cell]
                return path[::-1]
            for neighbor in self.neighbors(cell, blocked):
                if neighbor not in parent:
                    parent[neighbor] = cell
                    queue.append(neighbor)
        return None

    def distance(self, start, target, blocked=()):
        """Return the distance from start to target avoiding blocked cells, or None."""
        path = self.shortest_path(start, target, blocked)
        return len(path) - 1 if path is not None else None


WORDS = dict(stimulus="animation", episode="episode", viewing="watching", view="watch")
WORLD_INTERFACE = '''```python
class World:
    """One episode, as read from the animation. A cell is a tuple (col, row); (0, 0) is the
    top-left cell, col grows to the right and row grows downward. Frame 0 is the start; each
    later frame is one time step after the frame before it."""

    width: int        # number of columns
    height: int       # number of rows
    n_frames: int     # frames are numbered 0 .. n_frames - 1
    star: tuple       # cell of the star; it never moves
    red: list         # red[t] is the red player's cell in frame t
    blue: list        # blue[t] is the blue player's cell in frame t
    boxes: list       # boxes[t] is a list of the box cells in frame t; boxes[t][i] is the same box i in every frame
    held: list        # held[t] is the index i of the box the blue player is holding in frame t, or None
    walls: frozenset  # each wall is frozenset({cell_a, cell_b}): the edge between these two adjacent cells is blocked
    time_left: list   # time_left[t] is the number shown under "time left:" in frame t
    result: str       # the word shown under "result:" when the animation ends: {RESULT_WORDS}

    def neighbors(self, cell, blocked=()) -> list:
        """Cells one step up, down, left or right of `cell` that are inside the grid, not
        separated from `cell` by a wall, and not in `blocked` (any collection of cells)."""

    def shortest_path(self, start, target, blocked=()) -> list | None:
        """A shortest list of cells from `start` to `target`, both included, moving one step at
        a time. Walls are always respected. Cells in `blocked` (any collection of cells) cannot
        be entered. Returns None if there is no such path. If several shortest paths exist, an
        arbitrary one is returned."""

    def distance(self, start, target, blocked=()) -> int | None:
        """The number of steps on a shortest path from `start` to `target` under the same rules
        (0 if they are the same cell), or None if there is no path."""
```'''


def interface(scenes):
    """Return the World stub with the terminal display words observed in scenes."""
    results = sorted({scene["display"][-1]["result"] for scene in scenes})
    return WORLD_INTERFACE.replace("{RESULT_WORDS}", " or ".join(map(json.dumps, results)))


def world(scene):
    """Build a World from scene, raising ValueError with the missing or inconsistent field."""
    try:
        return World.from_scene(scene)
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError(f"malformed Wu scene: {error}") from error
