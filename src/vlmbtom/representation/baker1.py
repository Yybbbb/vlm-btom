"""World and controls for the food-truck animations."""
from vlmbtom.tasks.baker import CUISINES, PARKING_SPOTS
from .baker_geometry import check_path, pair
from .world import Inventory, World, fixed, moving

STIMULUS = "animation"
INVENTORY = Inventory(('student', 'building', 'spot', 'truck'), {'eating': False})


def _walkable(width, height, buildings):
    """Return cells inside width by height excluding buildings. Invalid building extents raise ValueError."""
    cells = {(x, y) for x in range(1, width+1) for y in range(1, height+1)}
    for x, y, w, h in buildings:
        if min(x, y, w, h) < 1 or x+w-1 > width or y+h-1 > height:
            raise ValueError("building outside map or empty")
        cells.difference_update((i, j) for i in range(x, x+w) for j in range(y, y+h))
    return cells


def world(scene):
    """Return the World encoded by scene or raise ValueError for unusable data."""
    try:
        width, height = pair(scene["size"])
        buildings = [pair(b["origin"]) + pair(b["size"]) for b in scene["buildings"]]
        cells = _walkable(width, height, buildings)
        spots = [pair(p) for p in scene["parking_spots"]]
        if len(set(spots)) != PARKING_SPOTS or len(spots) != PARKING_SPOTS or not set(spots) <= cells:
            raise ValueError("expected two distinct walkable parking spots")
        occupied_spots = set()
        for truck in scene["trucks"]:
            cuisine = truck["cuisine"]
            if cuisine not in CUISINES:
                raise ValueError("unknown truck cuisine")
            if truck["cell"] is not None:
                pos = pair(truck["cell"])
                if pos not in spots or pos in occupied_spots:
                    raise ValueError("truck requires a distinct parking spot")
                occupied_spots.add(pos)
        path = [pair(p) for p in scene["path"]]
        check_path(path, cells, allow_pause=True)

        def cell(pos):
            """Map bottom-left position pos to a top-left cell. Invalid pairs raise ValueError."""
            x, y = pos
            return x-1, height-y

        ground = {cell(p) for p in cells}
        things = {"student": moving("student", [cell(p) for p in path])}
        for i, (x,y,w,h) in enumerate(buildings):
            footprint = [cell((u,v)) for u in range(x,x+w) for v in range(y,y+h)]
            things[f"building_{i}"] = fixed("building", footprint)
        for i, p in enumerate(spots):
            things[f"spot_{i}"] = fixed("spot", [cell(p)])
        for i, truck in enumerate(scene["trucks"]):
            occupied = [] if truck["cell"] is None else [cell(truck["cell"])]
            things[f"truck_{i}"] = fixed("truck", occupied)
        eating = scene["eating"] if "eating" in scene else path[-1] in occupied_spots
        if type(eating) is not bool:
            raise ValueError("eating must be boolean")
        facts = {"eating": eating}
        return World(len(path), things, ground, facts, INVENTORY)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed food-truck scene: {exc}") from exc


def describe(scene):
    """Describe map, student track and recorded display facts in scene. Invalid scenes raise ValueError."""
    w = world(scene)
    width, height = scene["size"]
    buildings = [tuple(b["origin"]) + tuple(b["size"]) for b in scene["buildings"]]
    spots = [tuple(p) for p in scene["parking_spots"]]
    trucks = {tuple(t["cell"]): t["cuisine"] for t in scene["trucks"] if t["cell"] is not None}
    contents = [f"{pos}: {trucks.get(pos, 'empty')}" for pos in spots]
    path = list(map(tuple, scene["path"]))
    return (f"The map is {width} columns by {height} rows. Coordinates start at (1, 1) at bottom left. "
            f"Buildings (x, y, width, height): {buildings}. Parking spots: {', '.join(contents)}. "
            f"The student's successive cells are {path}. Eating in the last picture: {w.fact('eating')}.")


def frames_caption(shown, total):
    """Return a caption for shown of total animation pictures in temporal order."""
    return f"The pictures show {shown} of the {total} frames of one animation, in order."
