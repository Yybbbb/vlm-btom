"""Validate Wu scenes."""

from ...tasks.wu_frames import as_cell


def invalid_reason(scene: dict, n_frames: int) -> str | None:
    """Return the reason scene is impossible, or None if it passes every rule.

    Rules: well-formed; one entry per frame shown; everything inside the grid;
    walls join adjacent cells; from one frame to the next each agent and each
    box moves at most one cell (no diagonals, no jumps); agents never cross a
    wall. n_frames is the expected display length.
    """
    try:
        normalized = canonical(scene)
    except (ValueError, TypeError) as error:
        return str(error)
    width, height = normalized["grid"]
    if width <= 0 or height <= 0:
        return "empty grid"
    if len(normalized["frames"]) != n_frames:
        return "wrong number of frames"
    for track in normalized["box_tracks"]:
        for start, end in zip(track, track[1:]):
            if abs(start[0] - end[0]) + abs(start[1] - end[1]) > 1:
                return "a box jumps or moves diagonally"

    def inside(cell):
        """Return whether cell lies within the scene bounds."""
        return 0 <= cell[0] < width and 0 <= cell[1] < height

    cells = [
        normalized["goal"],
        *[cell for box in normalized["boxes"] for cell in box],
        *normalized["red_path"],
        *normalized["blue_path"],
        *[cell for wall in normalized["walls"] for cell in wall],
    ]
    if not all(map(inside, cells)):
        return "something lies outside the grid"
    return _movement_reason(normalized)


def _movement_reason(normalized):
    """Return the first wall or player movement violation in normalized geometry, or None."""
    walls = set(normalized["walls"])
    for start, end in walls:
        if abs(start[0] - end[0]) + abs(start[1] - end[1]) != 1:
            return "a wall joins cells that are not adjacent"
    for name in ("red_path", "blue_path"):
        path = normalized[name]
        if not path:
            return f"{name} is empty"
        for start, end in zip(path, path[1:]):
            if abs(start[0] - end[0]) + abs(start[1] - end[1]) != 1:
                return f"{name} jumps or moves diagonally"
            if tuple(sorted((start, end))) in walls:
                return f"{name} crosses a wall"
    return None


def canonical(scene: dict) -> dict:
    """Return scene with tuple coordinates and sorted walls and boxes. Require the tracks
    from with_paths and raise ValueError on malformed input."""
    try:
        return {
            "grid": (int(scene["grid"]["width"]), int(scene["grid"]["height"])),
            "walls": sorted(
                {tuple(sorted((as_cell(start), as_cell(end)))) for start, end in scene["walls"]}
            ),
            "goal": as_cell(scene["goal"]),
            "boxes": sorted((as_cell(box["start"]), as_cell(box["end"])) for box in scene["boxes"]),
            "red_path": [as_cell(cell) for cell in scene["red_path"]],
            "blue_path": [as_cell(cell) for cell in scene["blue_path"]],
            "frames": [
                (
                    as_cell(positions["red"]),
                    as_cell(positions["blue"]),
                    tuple(sorted(as_cell(box) for box in positions["boxes"])),
                )
                for positions in scene["frames"]
            ],
            "box_tracks": [[as_cell(cell) for cell in track] for track in scene["box_tracks"]],
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"malformed scene: {error}") from error
