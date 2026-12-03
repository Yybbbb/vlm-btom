"""Assemble, validate and rank sampled food-hall scenes."""

import json

from ..sampling import proposals
from ..selection import score, select
from ..comparison import rgb_error
from ..rules import check_hall_scene
from vlmbtom.tasks.baker_pictures import hall_still

PROMPT = ("The food hall is drawn as square cells with black outlines. A dashed segment on a "
          "cell edge marks the entrance. The student is a disc with two eyes in the final cell. "
          "Trace the continuous path from entrance to student. Where the student doubles back, "
          "the returning stretch is drawn beside the earlier one. Include every cell in order, "
          "including repeated visits. Use the printed integer cell numbers. "
          'Reply only as JSON with keys "entrance" (entrance cell), '
          '"final_cell" (student cell), and "path" (ordered list of cells).')


def assemble(answer, layout, introductory):
    """Map integer cell numbers to the measured layout and validate the resulting path."""
    def cell(value):
        """Return a known cell ID, decoding a JSON string when supplied."""
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"unreadable hall cell {value!r}") from exc
        if type(value) is int and str(value) in layout["cell_coordinates"]:
            return value
        raise ValueError(f"unknown hall cell {value!r}")

    if not isinstance(answer, dict) or not isinstance(answer.get("path"), list):
        raise ValueError("expected object with path list")
    scene = dict(layout, introductory=introductory, entrance=cell(answer.get("entrance")),
                 final_cell=cell(answer.get("final_cell")), path=[cell(v) for v in answer["path"]])
    check_hall_scene(scene)
    return scene


def reconstruction_error(source, scene):
    """Return normalized RGB mean squared error between RGB source (image or pixel array) and redrawn scene."""
    with hall_still(scene) as drawing:
        return rgb_error(source, drawing)


def read(client, shown, image, layout, introductory, position):
    """Score numbered-cell replies on the shared sampling schedule and return the selected scene or failure.

    The replies are the stage "path_reading" at position (task and trial)."""
    candidates = []
    for reply in proposals(client, shown, PROMPT, dict(position, stage="path_reading")):
        reason = reply["reason"]
        scene = None
        if reason is None:
            try:
                scene = assemble(reply["scene"], layout, introductory)
            except ValueError as exc:
                reason = str(exc)
        candidates.append(dict(scene=scene, reasons=[reason] if reason else []))
    score(candidates, lambda scene: reconstruction_error(image, scene))
    index, audit = select(candidates)
    return dict(scene=candidates[index]["scene"] if index is not None else None, failure=audit["failure"])
