"""World and controls for the food-hall pictures."""
from .baker_geometry import check_path, pair
from .world import Inventory, World, fixed, moving

STIMULUS = "picture"
INVENTORY = Inventory(('student', 'entrance', 'corridor', 'hallway', 'spot'), {'all_carts_open': False})


def world(scene):
    """Return the World encoded by scene or raise ValueError for unusable data."""
    try:
        coordinates = {int(i): pair(pos) for i, pos in scene["cell_coordinates"].items()}
        left = min(x for x,y in coordinates.values())
        top = min(y for x,y in coordinates.values())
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
        entrance = positions[scene["entrance"]]
        path = [positions[i] for i in scene["path"]]
        check_path(path, set(cells), allow_pause=False)
        if path[0] != entrance or path[-1] != positions[scene["final_cell"]]:
            raise ValueError("path endpoints disagree with entrance or final cell")
        introductory = scene["introductory"]
        if type(introductory) is not bool:
            raise ValueError("introductory must be boolean")
        things = {"entrance": fixed("entrance", [entrance]), "student": moving("student", path),
                  "corridor": fixed("corridor", corridor)}
        for name, ids in halls.items():
            things[name+"_hallway"] = fixed("hallway", [positions[i] for i in ids])
        for name, i in spots.items():
            things[name] = fixed("spot", [positions[i]])
        ground = set(cells)
        return World(len(path), things, ground, {"all_carts_open": introductory}, INVENTORY)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed food-hall scene: {exc}") from exc


def describe(scene):
    """Return the cells, locations, path and availability condition in scene."""
    w = world(scene)
    availability = ("Every cart is open." if w.fact("all_carts_open") else
                    "Afghani and Burmese carts may be open or closed. The Colombian cart is open.")
    spots = ", ".join(f"{name} {cell}" for name in w.names("spot") for cell in w.cells(name))
    return (f"Coordinates increase rightward and downward. The hall cells are {sorted(w.walkable)}. "
            f"The entrance is {w.cell('entrance')}. The cart spots are {spots}. "
            f"The student's path is {[w.cell('student', step) for step in range(w.steps)]}. {availability}")


def frames_caption(shown, total):
    """Return a caption for shown of total pictures of the hall."""
    return f"The image shows the food-hall picture ({shown} of {total})."
