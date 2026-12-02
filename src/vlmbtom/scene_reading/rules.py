"""Each task's rules for a fixed reader's scene. A check returns None or raises ValueError naming the broken rule.

read_scenes applies the check of each task to every reading; the baker1 and baker2 readers also apply theirs
while choosing a scene.
"""
from vlmbtom.tasks.aboody import ENTRANCE_NODE, FIELD_HEIGHT, FIELD_WIDTH
from vlmbtom.tasks.baker import CUISINES, MIN_PATH_CELLS, PARKING_SPOTS

from .aboody1.scene import SIDES, invalid as egg_faults
from .aboody2.scene import invalid as pirate_fault


class RejectedReading(ValueError):
    """The reader explicitly rejected the trial evidence."""


def episode_scene(episode):
    """Join a Wu reader episode's tracks and panel readings, raising RejectedReading for an unusable frame."""
    geometry = episode["scene"]
    if geometry is None:
        raise RejectedReading(episode["no_scene_reason"] or "no scene")
    display = []
    for index, (frame, panel) in enumerate(zip(geometry["frames"], episode["frames"], strict=True)):
        if (
            panel["time_left"] is None
            or len(panel["held"]) > 1
            or any(c not in frame["boxes"] for c in panel["held"])
        ):
            raise RejectedReading(f"invalid time or held at frame {index}: {panel}")
        display.append(
            dict(boxes=frame["boxes"], **{k: panel[k] for k in ("time_left", "result", "held")})
        )
    if not display or display[-1]["result"] is None:
        raise RejectedReading("missing final result")
    return dict(geometry, display=display)


def check_wu_scene(scene):
    """Check a Wu scene: cells for both players in every frame, box tracks that agree with the displayed boxes,
    at most one held box and that one a box, the time left in every frame, a final result, an integer grid
    size and a goal cell."""
    try:
        frames = scene["frames"]
        if not all(isinstance(frame[player], (list, tuple)) for frame in frames for player in ("red", "blue")):
            raise ValueError("a player position is not a cell")
        boxes = [[tuple(track[index]) for track in scene["box_tracks"]] for index in range(len(frames))]
        for positions, frame in zip(boxes, scene["display"], strict=True):
            if set(positions) != set(map(tuple, frame["boxes"])):
                raise ValueError("display boxes disagree with tracks")
            if len(frame["held"]) > 1:
                raise ValueError("multiple held boxes")
            if frame["time_left"] is None:
                raise ValueError("missing display time")
            if frame["held"] and tuple(frame["held"][0]) not in positions:
                raise ValueError("the held box is not one of the boxes")
        if not scene["display"][-1]["result"]:
            raise ValueError("missing terminal result")
        if type(scene["grid"]["width"]) is not int or type(scene["grid"]["height"]) is not int:
            raise ValueError("grid width and height must be integers")
        if not isinstance(scene["goal"], (list, tuple)):
            raise ValueError("the goal is not a cell")
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError(f"malformed Wu scene: {error}") from error


def check_egg_scene(scene):
    """Check an egg-hunt scene with the reader's field checks, and that no field repeats a node identifier
    (the entrance is node ENTRANCE_NODE)."""
    reasons = egg_faults(scene, {side: (range(FIELD_WIDTH), range(FIELD_HEIGHT)) for side in SIDES})
    if reasons:
        raise ValueError(", ".join(reasons))
    for side in SIDES:
        nodes = [node for node, _, _ in scene[side]["eggs"]]
        if ENTRANCE_NODE in nodes or len(set(nodes)) != len(nodes):
            raise ValueError(f"{side} has a repeated node identifier")


def check_pirate_scene(scene):
    """Check a pirate scene: a positive square grid, nonempty land, and the reader's island checks on land,
    beach, ship, map and route."""
    if not isinstance(scene, dict) or set(scene) != {"width", "height", "land", "beach", "ship", "map", "fetched_map"}:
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
    reason = pirate_fault(reading, (range(width + 1), range(height + 1)))
    if reason:
        raise ValueError(reason)


def _pair(value):
    """Return value as a pair of integer coordinates or raise ValueError."""
    if not isinstance(value, (tuple, list)) or len(value) != 2 or any(type(n) is not int for n in value):
        raise ValueError("expected two integer coordinates")
    return tuple(value)


def _check_path(path, cells, allow_pause):
    """Check that path stays in cells and moves one cell at a time, repeating a cell only if allow_pause."""
    if len(path) < MIN_PATH_CELLS or not set(path) <= cells:
        raise ValueError("path requires at least two positions within the walkable cells")
    for (x, y), (u, v) in zip(path, path[1:]):
        steps = abs(x-u) + abs(y-v)
        if steps > 1 or (steps == 0 and not allow_pause):
            raise ValueError("invalid step in path")


def _walkable(width, height, buildings):
    """Return the cells inside width by height outside the buildings. Invalid building extents raise ValueError."""
    cells = {(x, y) for x in range(1, width+1) for y in range(1, height+1)}
    for x, y, w, h in buildings:
        if min(x, y, w, h) < 1 or x+w-1 > width or y+h-1 > height:
            raise ValueError("building outside map or empty")
        cells.difference_update((i, j) for i in range(x, x+w) for j in range(y, y+h))
    return cells


def check_truck_scene(scene):
    """Check a food-truck scene: buildings inside the map, two distinct walkable parking spots, known cuisines
    with a truck on a distinct spot, a path of single steps on walkable cells (pauses allowed), and an eating
    verdict, when the reading has one, that is true or false."""
    try:
        width, height = _pair(scene["size"])
        buildings = [_pair(b["origin"]) + _pair(b["size"]) for b in scene["buildings"]]
        cells = _walkable(width, height, buildings)
        spots = [_pair(p) for p in scene["parking_spots"]]
        if len(set(spots)) != PARKING_SPOTS or len(spots) != PARKING_SPOTS or not set(spots) <= cells:
            raise ValueError("expected two distinct walkable parking spots")
        occupied_spots = set()
        for truck in scene["trucks"]:
            if truck["cuisine"] not in CUISINES:
                raise ValueError("unknown truck cuisine")
            if truck["cell"] is not None:
                pos = _pair(truck["cell"])
                if pos not in spots or pos in occupied_spots:
                    raise ValueError("truck requires a distinct parking spot")
                occupied_spots.add(pos)
        _check_path([_pair(p) for p in scene["path"]], cells, allow_pause=True)
        if "eating" in scene and type(scene["eating"]) is not bool:
            raise ValueError("eating must be boolean")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed food-truck scene: {exc}") from exc


def check_hall_scene(scene):
    """Check a food-hall scene: a horizontal corridor of consecutive cells holding the entrance, north, west
    and east hallways that run from the corridor to their cart spots, a layout that matches the cell
    coordinates, a path of single steps from the entrance to the final cell, and a true-or-false introductory
    flag."""
    try:
        coordinates = {int(i): _pair(pos) for i, pos in scene["cell_coordinates"].items()}
        left = min(x for x, y in coordinates.values())
        top = min(y for x, y in coordinates.values())
        positions = {i: (x-left, y-top) for i, (x, y) in coordinates.items()}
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
            direction = -1 if name == "north" else 1
            expected = [(x, junction[1] + direction * step) for step in range(1, len(hallway)+1)]
            if junction not in corridor or [positions[i] for i in hallway] != expected:
                raise ValueError("hallway must extend from a corridor junction to its spot")
            layout.extend(hallway)
        if set(layout) != set(positions) or len(layout) != len(set(cells)) or len(set(cells)) != len(cells):
            raise ValueError("hall layout and cell coordinates disagree")
        path = [positions[i] for i in scene["path"]]
        _check_path(path, set(cells), allow_pause=False)
        if path[0] != positions[scene["entrance"]] or path[-1] != positions[scene["final_cell"]]:
            raise ValueError("path endpoints disagree with entrance or final cell")
        if type(scene["introductory"]) is not bool:
            raise ValueError("introductory must be boolean")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed food-hall scene: {exc}") from exc


RULES = {"wu1": check_wu_scene, "wu2": check_wu_scene, "aboody1": check_egg_scene, "aboody2": check_pirate_scene,
         "baker1": check_truck_scene, "baker2": check_hall_scene}
