"""Represent a participant's egg-hunt picture on a shared two-field grid."""
from vlmbtom.tasks.aboody import ENTRANCE_NODE, FIELD_HEIGHT, FIELD_WIDTH
from ..scene_reading.aboody1.scene import SIDES, invalid
from .world import Inventory, World, fixed, rectangle

STIMULUS = "picture"
INVENTORY = Inventory(('entrance', 'egg'), {'chosen': False})


def frames_caption(shown, total):
    """Return the caption for shown of total images. Raise ValueError unless both counts equal one."""
    if shown != 1 or total != 1:
        raise ValueError("expected one displayed picture for this trial")
    return "The image above shows the picture participants saw."


def world(scene):
    """Return a World for the egg scene or raise ValueError with its validation errors."""
    reasons = invalid(scene, {side: (range(FIELD_WIDTH), range(FIELD_HEIGHT)) for side in SIDES})
    if reasons:
        raise ValueError(", ".join(reasons))
    things = {}
    ground = set()
    for offset, side in zip((0, FIELD_WIDTH+1), SIDES, strict=True):
        raw = scene[side]
        ground.update((x+offset, y) for x,y in rectangle(FIELD_WIDTH, FIELD_HEIGHT))
        entrance_x = FIELD_WIDTH-1 if side == "left" else offset
        things[side+"_entrance"] = fixed("entrance", [(entrance_x, FIELD_HEIGHT-1)])
        seen = {ENTRANCE_NODE}
        for node, x, y in raw["eggs"]:
            if node in seen:
                raise ValueError(f"{side} has a repeated node identifier")
            seen.add(node)
            column = entrance_x-x if side == "left" else entrance_x+x
            row = FIELD_HEIGHT - 1 - y
            things[f"{side}_egg_{column}_{row}"] = fixed(
                "egg", [(column, row)]
            )
    return World(1, things, ground, {"chosen": scene["choice"]}, INVENTORY)


def describe(scene):
    """Return the recorded field-local positions and choice for scene. Invalid fields raise ValueError."""
    world(scene)
    lines = ["Positions are (x, y) in grid steps from each field's own entrance."]
    for side in SIDES:
        field = scene[side]
        eggs = [(x,y) for _,x,y in field["eggs"]]
        prize = next((x,y) for node,x,y in field["eggs"] if node == field["prize_node"])
        lines.append(f"The {side} field has entrance (0, 0), eggs at {eggs}, and the prize at {prize}.")
    lines.append(f"Sarah chose the {scene['choice']} field.")
    return "\n".join(lines)
