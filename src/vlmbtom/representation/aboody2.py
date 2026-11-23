"""Represent the grid and route in a participant's pirate picture."""
from ..scene_reading.aboody2.scene import invalid
from .world import Inventory, World, fixed, rectangle

STIMULUS = "picture"
INVENTORY = Inventory(('land', 'beach', 'ship', 'map'), {'fetched_map': False})


def frames_caption(shown, total):
    """Return the caption for shown of total images. Raise ValueError unless both counts equal one."""
    if shown != 1 or total != 1:
        raise ValueError("expected one displayed picture for this trial")
    return "The image above shows the picture participants saw."


def world(scene):
    """Return a World for the picture scene or raise ValueError with its validation error."""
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
    reason = invalid(reading, (range(width + 1), range(height + 1)))
    if reason:
        raise ValueError(reason)
    things = {name: fixed(name, [tuple(scene[name])]) for name in ("beach","ship","map")}
    things["land"] = fixed("land", map(tuple, land))
    ground = rectangle(width, height)
    return World(1, things, ground, {"fetched_map": scene["fetched_map"]}, INVENTORY)


def describe(scene):
    """Return a plain-text account of the grid, cells and route stored in scene."""
    w = world(scene)
    route = "goes to the map before the island" if w.fact("fetched_map") else "goes directly to the island"
    return (f"The grid has {scene['width']} columns and {scene['height']} rows. Cells are (column, row), "
            f"counting from (0, 0) at the top left. The island land cells are {list(w.cells('land'))}. "
            f"The beach is at {w.cell('beach')}, the ship at {w.cell('ship')}, and the map at {w.cell('map')}. "
            f"The route {route}.")
