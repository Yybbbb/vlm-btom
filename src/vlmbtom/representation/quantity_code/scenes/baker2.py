"""Expose food-hall observations to generated quantity functions."""
from dataclasses import dataclass

from .baker_geometry import check_path, distance, occluded, pair

WORDS = dict(stimulus="picture", episode="picture", viewing="looking at", view="see")
WORLD_INTERFACE = '''```python
class World:
    """One picture of the food hall: a corridor with three hallways, drawn as square cells. A cell
    is (x, y); x grows to the right and y grows upward."""

    cells: list           # all cells of the hall
    entrance: tuple       # the cell where the student enters
    spots: dict           # spots["north"], spots["west"], spots["east"]: the cell at the end of each hallway, where a cart can stand
    path: list            # the cells the student went through, in order, starting at the entrance
    all_carts_open: bool  # True for the introductory scenarios, where participants were told that every cart is open

    def sees(self, start, cell) -> bool:
        """Whether `cell` is in line of sight from the cell `start`."""

    def distance(self, start, target) -> int | None:
        """The number of steps on a shortest path between two cells of the hall, moving one cell
        at a time; None if there is no path."""
```'''


def interface(scenes):
    """Return the fixed food-hall interface shared by all scenes."""
    return WORLD_INTERFACE


@dataclass(slots=True)
class World:
    """Store the map and path shown in a food-hall picture."""

    cells: list
    entrance: tuple
    spots: dict
    path: list
    all_carts_open: bool

    def sees(self, start, cell):
        """Return visibility along the line from start to the center of cell."""
        if start not in self.cells or cell not in self.cells:
            return False
        walls = [(x, y, 1, 1) for x in range(min(start[0], cell[0]), max(start[0], cell[0])+1)
                for y in range(min(start[1], cell[1]), max(start[1], cell[1])+1)
                if (x, y) not in self.cells]
        return not occluded(start, *cell, walls)

    def distance(self, start, target):
        """Return shortest hall distance from start to target, or None."""
        return distance(self.cells, start, target)


def world(scene):
    """Return the World encoded by scene or raise ValueError for unusable data."""
    try:
        coordinates = {int(i): pair(pos) for i, pos in scene["cell_coordinates"].items()}
        top = max(y for x, y in coordinates.values())
        positions = {i: (x, top-y) for i, (x, y) in coordinates.items()}
        cells = list(positions.values())
        halls = scene["hallways"]
        spots = scene["cart_spots"]
        if set(halls) != {"north", "west", "east"} or set(spots) != set(halls):
            raise ValueError("expected north, west and east hallways and parking spots")
        layout = list(scene["corridor"])
        corridor = [positions[i] for i in layout]
        if not corridor or any(y != corridor[0][1] for x, y in corridor):
            raise ValueError("expected a horizontal corridor")
        columns = sorted(x for x, y in corridor)
        if columns != list(range(columns[0], columns[-1]+1)):
            raise ValueError("corridor cells must be consecutive")
        if scene["entrance"] not in layout:
            raise ValueError("entrance must be on the corridor")
        for name, hallway in halls.items():
            if not hallway or hallway[-1] != spots[name]:
                raise ValueError("cart spot must be the last cell of its hallway")
            x, _ = positions[hallway[0]]
            junction = (x, corridor[0][1])
            direction = 1 if name == "north" else -1
            expected = [(x, junction[1] + direction * step) for step in range(1, len(hallway)+1)]
            if junction not in corridor or [positions[i] for i in hallway] != expected:
                raise ValueError("hallway must extend from a corridor junction to its spot")
            layout.extend(hallway)
        if set(layout) != set(positions) or len(layout) != len(set(cells)) or len(set(cells)) != len(cells):
            raise ValueError("hall layout and cell coordinates disagree")
        entrance = positions[scene["entrance"]]
        path = [positions[i] for i in scene["path"]]
        check_path(path, set(cells), allow_pause=False)
        if path[0] != entrance or path[-1] != positions[scene["final_cell"]]:
            raise ValueError("path endpoints disagree with entrance or final cell")
        introductory = scene["introductory"]
        if type(introductory) is not bool:
            raise ValueError("introductory must be boolean")
        return World(cells, entrance, {name: positions[i] for name, i in spots.items()}, path, introductory)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed food-hall scene: {exc}") from exc
