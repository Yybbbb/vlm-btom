"""Readings written from the scenes' truth (the original papers' stimulus data, each trial's "truth"), in the form of
the VLM's readings: named objects, a coordinate frame and entries. Only what can be seen is written (positions,
routes, end points, choices and the text shown), never a mental-state word; a reading may not use the words that
tell the scale's ends apart (run_task's answer words). Shared with the component 0-3 ablations.
"""
import json

from vlmbtom.representation.format_choice.proposer import words
from vlmbtom.tasks.baker import CUISINES
from vlmbtom.tasks.baker_pictures import occluded


def _entry(name, value, note):
    return f"{name} = {json.dumps(value)} ({note})"


def wu(truth):
    """Return the reading of one Wu trial (wu1 or wu2) from its truth: the grid, walls, star and every frame's cells
    of the two players and the boxes, the boxes the blue player holds, the time left and the result shown."""
    width, height = truth["grid"]["width"], truth["grid"]["height"]
    frames, display = truth["frames"], truth["display"]
    last = len(frames) - 1
    boxes = len(truth["box_tracks"])
    frame = dict(description=f"Shared {width}x{height} experiment grid. x = column index (0 left to {width - 1} right), "
                             f"y = row index (0 top to {height - 1} bottom).",
                 unit="cell", origin="top_left", x_axis="right", y_axis="down", extent=[width, height],
                 coordinates="cell")
    every = f"in each frame, frames 0 to {last} in order"
    lines = ["These entries describe one animation:",
             "red_player: red circle with two white eyes",
             "blue_player: blue circle with two white eyes",
             *(f"box_{k}: black square" for k in range(1, boxes + 1)),
             "star: yellow five-pointed star",
             "wall: thick black barrier on the edge between two neighbouring cells",
             f"Coordinate frame: {json.dumps(frame)}",
             _entry("walls", truth["walls"], "Each wall lies on the edge between the two listed neighbouring cells, "
                                             "constant across frames."),
             _entry("star_cell", truth["goal"], "Cell containing the star, constant across frames."),
             _entry("red_cell", [f["red"] for f in frames], f"Cell occupied by the red player {every}.")
             + " [action of red_player]",
             _entry("blue_cell", [f["blue"] for f in frames], f"Cell occupied by the blue player {every}.")
             + " [action of blue_player]"]
    for k, track in enumerate(truth["box_tracks"], 1):
        lines.append(_entry(f"box_{k}_cell", track, f"Cell occupied by box {k} {every}.") + f" [action of box_{k}]")
    lines += [_entry("held_box_cells", [d["held"] for d in display],
                     f"Cells of the boxes the blue player is holding {every}; empty when none."),
              _entry("time_left", [d["time_left"] for d in display], f"Time shown as left {every}."),
              _entry("outcome", [d["result"] or "pending" for d in display],
                     f"Text shown in the result field {every}; pending while none is shown.")]
    return "\n".join(lines)


def baker(truth):
    """Return the reading of one Baker campus trial (baker1) from its truth: the map, the building, the parking spots,
    each truck's cell, the spot marked "?" in the question picture, and every frame's cell of the student, the
    parking spots the map does not shade from him (as baker_pictures shades the map) and whether he is shown eating.
    """
    width, height = truth["size"]
    path = truth["path"]
    last = len(path) - 1
    buildings = [tuple(b["origin"] + b["size"]) for b in truth["buildings"]]
    spots = truth["parking_spots"]
    trucks = {t["cuisine"]: t["cell"] for t in truth["trucks"]}

    def seen(cell):
        return [spot for spot in spots if not occluded(tuple(cell), spot[0], spot[1], buildings)]

    frame = dict(description=f"Campus map of {width}x{height} cells. x = column index (1 left to {width} right), "
                             f"y = row index (1 bottom to {height} top).",
                 unit="cell", origin="bottom_left", x_axis="right", y_axis="up", extent=[width, height],
                 coordinates="cell")
    every = f"in each frame, frames 0 to {last} in order"
    lines = ["These entries describe one animation:",
             "harold: small blue face marker with two eyes, the student walking on the campus map",
             "building: solid black rectangle that the student can neither walk through nor see through",
             "parking_spot: yellow square where a food truck can park",
             *(f"{c.lower()}_truck: food-truck icon with the letter {c[0]}" for c in CUISINES),
             f"Coordinate frame: {json.dumps(frame)}",
             _entry("building_cells", [[x, y, x + w - 1, y + h - 1] for x, y, w, h in buildings],
                    "Each building covers the cells from column x0 to x1 and from row y0 to y1, written "
                    "[x0, y0, x1, y1], constant across frames."),
             _entry("parking_spot_cells", spots, "Cells of the parking spots, constant across frames."),
             _entry("question_spot_cell", spots[1], 'The parking spot drawn with a red "?" in the question picture, '
                                                    "which shows the student at his starting cell."),
             *(_entry(f"{c.lower()}_truck_cell", trucks[c], f"Cell of the {c} truck, constant across frames; null "
                                                            "when it is not on campus.") for c in CUISINES),
             _entry("harold_cell", path, f"Cell occupied by the student {every}.") + " [action of harold]",
             _entry("harold_unshaded_spots", [seen(cell) for cell in path],
                    f"Parking spot cells that the map does not shade as hidden from the student by a building {every}.")
             + " [action of harold]",
             _entry("harold_eating", [i == last and cell in trucks.values() for i, cell in enumerate(path)],
                    f"Whether the student is drawn eating (puffed cheeks) {every}.") + " [action of harold]"]
    return "\n".join(lines)


WRITERS = {"wu1": wu, "wu2": wu, "baker1": baker}


def reading(task, trial, restricted=()):
    """Return the truth reading of trial (with its "truth") in task. Raise ValueError when it uses a restricted
    word (the answer words of the task's scales)."""
    text = WRITERS[task](trial["truth"])
    found = words(text) & set(restricted)
    if found:
        raise ValueError(f"the truth reading of {task} trial {trial['id']} uses the answer words {sorted(found)}")
    return text
