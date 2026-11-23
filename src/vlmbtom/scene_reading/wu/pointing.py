"""Ask for first-frame object locations and validate grid coordinates."""

OBJECT_INSTRUCTIONS = (
    "The image shows a grid world seen from above. There is a red player, a blue player, "
    "some black boxes and a yellow star. Cells are [column, row], counted from 0, with "
    "[0, 0] at the top-left cell. Give the cell of the red player, the blue player, every box, and the star."
)


COORDINATE_SCHEMA = (
    'Reply as JSON: {"red": [col, row], "blue": [col, row], '
    '"boxes": [[col, row], ...], "goal": [col, row]}.'
)


def prompt(grid):
    """Build the first-frame pointing prompt for the supplied grid dimensions."""
    return (
        f"The grid has {grid['width']} columns and {grid['height']} rows. "
        + OBJECT_INSTRUCTIONS
        + "\n"
        + COORDINATE_SCHEMA
    )


def validate(pointer, grid):
    """Return the reason pointer coordinates violate grid rules, or None when valid."""
    if (
        not isinstance(pointer, dict)
        or set(pointer) != {"red", "blue", "goal", "boxes"}
        or not isinstance(pointer["boxes"], list)
    ):
        return "invalid shape"
    cells = [pointer[object_name] for object_name in ("red", "blue", "goal")] + pointer["boxes"]
    if any(
        not isinstance(cell, list)
        or len(cell) != 2
        or any(type(value) is not int for value in cell)
        for cell in cells
    ):
        return "invalid shape"
    if any(not (0 <= x < grid["width"] and 0 <= y < grid["height"]) for x, y in cells):
        return "outside grid"
    if len(set(map(tuple, cells))) != len(cells):
        return "shared cell"
    return None


def initial_scene(pointer, grid):
    """Return a first-frame scene from validated pointer coordinates and grid dimensions."""
    return {
        "grid": grid,
        "goal": pointer["goal"],
        "frames": [{object_name: pointer[object_name] for object_name in ("red", "blue", "boxes")}],
    }
