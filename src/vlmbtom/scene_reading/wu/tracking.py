"""Track objects and score reconstruction using first-frame exemplars."""

import numpy as np

# Foreground contrast cutoff from the Wu first-frame exemplar tracker (8-bit RGB).
FOREGROUND_CONTRAST = 40 / 255
# Require half the improvement that a perfect box exemplar gives over empty.
BOX_IMPROVEMENT = 0.5


def _match(patches, locations, width):
    """Match first-frame exemplars at locations to patches across a grid of width cells.
    Return background, exemplars and predicted player indices and box masks.
    """
    empty = np.median(patches[0], axis=0)
    exemplars = {}
    predictions = {}
    for name, cells in locations.items():
        prototype = np.median(
            patches[0, [coordinate[1] * width + coordinate[0] for coordinate in cells]], axis=0
        )
        mask = (np.abs(prototype - empty) > FOREGROUND_CONTRAST).any(axis=2)
        if not mask.any():
            raise ValueError("empty " + name + " mask")
        exemplars[name] = prototype
        if name != "box":
            continue
        target = patches[:, :, mask, :]
        presence = (((target - empty[mask]) ** 2 - (target - prototype[mask]) ** 2)).mean(
            axis=(-1, -2)
        )
        predictions[name] = presence > BOX_IMPROVEMENT * np.mean(
            (prototype[mask] - empty[mask]) ** 2
        )
    distances = {
        name: np.mean((patches - prototype) ** 2, axis=(-3, -2, -1), dtype=np.float64)
        for name, prototype in {"empty": empty, **exemplars}.items()
    }
    nonagent = np.minimum.reduce([distances[name] for name in ("empty", "box", "goal")])
    for agent in ("red", "blue"):
        predictions[agent] = (nonagent - distances[agent]).argmax(axis=1)
    return empty, exemplars, predictions


def _reconstruct(patches, width, goal, empty, exemplars, predictions):
    """Rebuild patches on a grid of width cells from goal, empty background, exemplars and
    predictions. Return positions for each frame and mean squared reconstruction error.
    """

    def cell(offset):
        """Return the column and row for flat patch offset."""
        return [int(offset % width), int(offset // width)]

    frames = []
    error = 0.0
    for frame_index, row in enumerate(patches):
        positions = {player: cell(predictions[player][frame_index]) for player in ("red", "blue")}
        positions["boxes"] = [
            cell(offset) for offset in np.flatnonzero(predictions["box"][frame_index])
        ]
        frames.append(positions)
        canvas = np.broadcast_to(empty, row.shape).copy()
        for name, cells in (
            ("goal", [goal]),
            ("box", positions["boxes"]),
            ("blue", [positions["blue"]]),
            ("red", [positions["red"]]),
        ):
            for coordinate in cells:
                canvas[coordinate[1] * width + coordinate[0]] = exemplars[name]
        error += float(np.mean((row - canvas) ** 2, dtype=np.float64))
    return frames, error / len(frames)


def track_objects(initial_scene, walls, patches):
    """Track objects from initial_scene within walls using ordered RGB cell patches.
    Return the reconstructed scene, mean squared error and any rejection reason.
    """
    grid = initial_scene["grid"]
    if patches is None:
        return None, None, "empty cell interior"
    start = initial_scene["frames"][0]

    locations = {player: [start[player]] for player in ("red", "blue")}
    locations["goal"] = [initial_scene["goal"]]
    locations["box"] = start["boxes"]
    if not locations["box"]:
        return None, None, "no box exemplars"
    try:
        empty, exemplars, predictions = _match(patches, locations, grid["width"])
    except ValueError as error:
        return None, None, str(error)
    frames, error = _reconstruct(
        patches, grid["width"], initial_scene["goal"], empty, exemplars, predictions
    )
    return (
        {"grid": grid, "walls": walls, "goal": initial_scene["goal"], "frames": frames},
        error,
        None,
    )
