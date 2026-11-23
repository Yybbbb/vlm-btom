"""Convert Wu reader records into validation worlds and scene-text controls."""
import json
from ..scene_reading.wu.scene import canonical
from .world import Inventory, RejectedReading, World, fixed, moving, rectangle

STIMULUS = "animation"
INVENTORY = Inventory(('player', 'star', 'box'), {'held': True, 'time_left': True, 'result': False})


def episode_scene(episode):
    """Join episode tracks and panel readings, raising ValueError for an unusable frame."""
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
    scene = dict(geometry, display=display)
    return scene


# Participant-facing explanation of the scene reader coordinates.
COORDINATE_LEGEND = "A scene reader produced this description of one animation. Cells are [column, row] and [0, 0] is the top-left cell. Walls are pairs of cells with a wall between them. Paths list the cells a player occupied, in order.\n"


def _convert(scene):
    """Convert scene tracks to a World. Missing or inconsistent readings raise lookup or value errors."""
    frames = scene["frames"]
    red = [tuple(frame["red"]) for frame in frames]
    blue = [tuple(frame["blue"]) for frame in frames]
    box_positions = [
        [tuple(track[index]) for track in scene["box_tracks"]]
        for index in range(len(frames))
    ]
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
    ground = rectangle(scene["grid"]["width"], scene["grid"]["height"])
    things = {"red": moving("player", red), "blue": moving("player", blue),
              "star": fixed("star", [tuple(scene["goal"])])}
    for i in range(len(scene["box_tracks"])):
        things[f"box_{i}"] = moving("box", [boxes[i] for boxes in box_positions])
    facts = dict(result=result, time_left=times, held=[None if i is None else f"box_{i}" for i in held])
    return World(len(times), things, ground, facts, INVENTORY)


def world(scene):
    """Build a World from scene, raising ValueError with the missing or inconsistent field."""
    try:
        return _convert(scene)
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError(f"malformed Wu scene: {error}") from error


def describe(scene):
    """Return the participant-facing coordinate legend and tracks for scene."""
    normalized = canonical(scene)
    description = {
        "grid": {"width": normalized["grid"][0], "height": normalized["grid"][1]},
        "walls": [list(map(list, wall)) for wall in normalized["walls"]],
        "goal": list(normalized["goal"]),
        "boxes": [
            {"start": list(start), "end": list(end)}
            for start, end in normalized["boxes"]
        ],
        "red_path": list(map(list, normalized["red_path"])),
        "blue_path": list(map(list, normalized["blue_path"])),
    }
    return COORDINATE_LEGEND + json.dumps(description)


def frames_caption(shown, total):
    """Describe how many of total animation frames are shown."""
    if shown == total:
        return "The images above are the frames of one animation, in order."
    return f"The images above are {shown} of the {total} frames of one animation, evenly spaced and in order."
