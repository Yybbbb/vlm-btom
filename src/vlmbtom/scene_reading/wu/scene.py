"""Derive object tracks and validate Wu scenes."""


def _box_tracks(frames):
    """Return one track per box across frames, matching displaced boxes nearest first."""
    tracks = [[box] for box in frames[0]["boxes"]]
    for positions in frames[1:]:
        occupied = set(positions["boxes"])
        if len(occupied) != len(tracks):
            raise ValueError("the number of boxes changes between frames")
        moved = [track for track in tracks if track[-1] not in occupied]
        unmatched = sorted(occupied - {track[-1] for track in tracks})
        for track in tracks:
            if track[-1] in occupied:
                track.append(track[-1])
        for track in moved:
            nearest = min(
                unmatched,
                key=lambda cell: abs(cell[0] - track[-1][0]) + abs(cell[1] - track[-1][1]),
            )
            unmatched.remove(nearest)
            track.append(nearest)

    return tracks


def with_paths(scene: dict) -> dict:
    """Return scene augmented with box tracks, endpoints and player paths.

    Boxes are followed from frame to frame: a box whose cell is still occupied
    stayed; the others are matched to the newly occupied cells, nearest first.
    Raises ValueError if the frames are malformed or the number of boxes changes.
    """
    try:
        frames = [
            {
                "red": _cell(positions["red"]),
                "blue": _cell(positions["blue"]),
                "boxes": sorted({_cell(box) for box in positions["boxes"]}),
            }
            for positions in scene["frames"]
        ]
    except (KeyError, TypeError) as error:
        raise ValueError(f"malformed frames: {error}") from error
    if not frames:
        raise ValueError("no frames")
    tracks = _box_tracks(frames)

    def path(player):
        """Return consecutive distinct positions for the given player."""
        cells = [list(frames[0][player])]
        for positions in frames[1:]:
            if list(positions[player]) != cells[-1]:
                cells.append(list(positions[player]))
        return cells

    return {
        **scene,
        "boxes": [{"start": list(track[0]), "end": list(track[-1])} for track in tracks],
        "box_tracks": [[list(cell) for cell in track] for track in tracks],
        "red_path": path("red"),
        "blue_path": path("blue"),
    }


def _cell(cell):
    """Return cell as an integer coordinate pair or raise ValueError."""
    if not (
        isinstance(cell, (list, tuple))
        and len(cell) == 2
        and all(isinstance(value, int) for value in cell)
    ):
        raise ValueError(f"not a cell: {cell!r}")
    return (cell[0], cell[1])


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
                {tuple(sorted((_cell(start), _cell(end)))) for start, end in scene["walls"]}
            ),
            "goal": _cell(scene["goal"]),
            "boxes": sorted((_cell(box["start"]), _cell(box["end"])) for box in scene["boxes"]),
            "red_path": [_cell(cell) for cell in scene["red_path"]],
            "blue_path": [_cell(cell) for cell in scene["blue_path"]],
            "frames": [
                (
                    _cell(positions["red"]),
                    _cell(positions["blue"]),
                    tuple(sorted(_cell(box) for box in positions["boxes"])),
                )
                for positions in scene["frames"]
            ],
            "box_tracks": [[_cell(cell) for cell in track] for track in scene["box_tracks"]],
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"malformed scene: {error}") from error
