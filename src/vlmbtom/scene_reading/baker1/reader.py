"""Read campus object crops and reconstruct animations."""
import math

import numpy as np
from PIL import Image

from ...vlm.client import ordered_map
from ..sampling import draws, score_options
from ..selection import merge, score, select
from ..comparison import rgb_error
from ..rules import check_truck_scene
from vlmbtom.tasks import baker_pictures
from vlmbtom.tasks.baker import CUISINES
from .perception import PictureError, bounds, detect, save_candidate_crops, geometry, track

# Response vocabulary follows the campus legend plus the abstention option.
OPTIONS = ["building", *[f"parking spot with {c} truck" for c in CUISINES],
           "empty parking spot", "student", "something else"]
# The classification prompts describe the task-wide display conventions.
LEGEND = ("Buildings are solid black rectangles. Parking spots have yellow backgrounds. "
          "K, L and M label Korean, Lebanese and Mexican trucks. The student is a small face. "
          "Shading marks the part of the map the student cannot see.")
CROP = LEGEND + " What is the object centered in the crop?"
# Participant instructions describe the terminal change in cheek shape.
EATING = ("The left crop shows the student in the first picture and the right crop in the last picture. "
          "Once the student has eaten, the cheeks of the face puff out. Has the student eaten in the last picture?")


# Enlarge each endpoint cell so the face is visible in the side-by-side crop.
FACE_CELL_WIDTH = 1024


def samples(scores):
    """Yield scene, seed and reason for aligned object scores. Invalid probabilities raise ValueError."""
    for seed, indices in draws([score["probabilities"] for score in scores]):
        labels = {str(i): OPTIONS[index] for i, index in enumerate(indices, 1)}
        yield dict(scene=dict(labels=labels), seed=seed, reason=None)


class RejectedReading(ValueError):
    """A proposal violates a map or path rule."""


def assemble(answer, objects, size):
    """Return buildings, parking_spots, trucks, initial path and size from answer and objects.

    size gives the lattice dimensions. Raise RejectedReading for incompatible labels."""
    labels = answer.get("labels") if isinstance(answer, dict) else None
    if not isinstance(labels, dict) or set(labels) != {str(i+1) for i in range(len(objects))}:
        raise RejectedReading("expected one label per numbered object")
    spots = []
    buildings = []
    trucks = {c: None for c in CUISINES}
    starts = []
    for i, obj in enumerate(objects, 1):
        label = labels[str(i)]
        cell = obj["origin"]
        if label not in OPTIONS:
            raise RejectedReading(f"unknown label for object {i}: {label}")
        if label == "something else":
            continue
        if label == "building":
            buildings.append(dict(origin=cell, size=obj["size"]))
        elif obj["size"] != [1, 1]:
            raise RejectedReading(f"{label} must occupy one cell")
        elif label == "student":
            if obj.get("on_nonfloor_background"):
                raise RejectedReading("student starts on a parking spot")
            starts.append(cell)
        else:
            spots.append(cell)
            if label != "empty parking spot":
                cuisine = CUISINES[OPTIONS.index(label)-1]
                if trucks[cuisine] is not None:
                    raise RejectedReading(f"duplicate {cuisine} truck")
                trucks[cuisine] = cell
    if len(starts) != 1:
        raise RejectedReading(f"expected one student, found {len(starts)}")
    scene = dict(size=size, buildings=buildings, parking_spots=spots, path=starts,
                 trucks=[dict(cuisine=c, cell=p) for c, p in trucks.items()])
    return scene


def frame_errors(scene, frames):
    """Return the normalized RGB mean squared error of scene for each image in frames.

    Raise KeyError for missing scene fields or ValueError for incompatible image shapes."""
    errors = []
    for i, frame in enumerate(frames):
        eating = scene["eating"] if i == len(frames)-1 else False
        picture = baker_pictures.truck_step(scene, i, eating=eating)
        errors.append(rgb_error(frame, picture))
    return errors


def save_face_pair(pictures, start, end, height, pitch, target):
    """Write the first and last student cells side by side to target and return None.

    Select start and end in ordered RGB pictures on a height-row lattice at pixel
    pitch. Raise IndexError for empty pictures and OSError on write failure.
    """
    pair = Image.new("RGB", (2 * FACE_CELL_WIDTH, FACE_CELL_WIDTH))
    for index, (picture, cell) in enumerate(((pictures[0], start), (pictures[-1], end))):
        box = bounds(cell, [1, 1], height, pitch)
        face = picture.crop(box).resize((FACE_CELL_WIDTH, FACE_CELL_WIDTH), Image.Resampling.NEAREST)
        pair.paste(face, (index * FACE_CELL_WIDTH, 0))
    pair.save(target)


def read(client, images, directory, position):
    """Read ordered images with client and write object and face crops into directory.

    Object k's label is the stage "object_label" at position (task and trial) with object k (from 1); whether the
    student has eaten is the stage "eating" with the start and end cells of the path. Return the candidates,
    selected scene, reconstruction error and supporting diagnostics. A picture failure names its frame.
    """
    prompts = dict(labels=CROP, eating=EATING)
    directory.mkdir(parents=True, exist_ok=True)
    pictures = []
    for path in images:
        with Image.open(path) as source:
            pictures.append(source.convert("RGB"))
    frames = [np.asarray(p) for p in pictures]
    try:
        pitch, size = geometry(pictures[0])
        objects = detect(pictures[0], pitch, size)
    except PictureError as exc:
        return dict(prompt=prompts, grid=None, objects=[], scores=[], replies=[], ending_scores=[],
                    candidates=[], selection=None, scene=None, error=None,
                    failure=f"{images[0]}: {exc}")
    crops = save_candidate_crops(pictures[0], objects, size[1], pitch, directory)
    scores = ordered_map(client, lambda job: score_options(client, CROP, OPTIONS, job[1],
                                                           position=dict(position, stage="object_label", object=job[0])),
                         list(enumerate(crops, 1)))
    replies = list(samples(scores))
    candidates = []
    tracking_failure = None
    ending_crops = {}
    for n, reply in enumerate(replies):
        try:
            if reply["reason"]:
                raise RejectedReading(reply["reason"])
            scene = assemble(reply["scene"], objects, size)
            scene["path"] = track(frames, images, scene["path"][0], size, pitch)
            try:
                check_truck_scene(scene)
            except ValueError as exc:
                raise RejectedReading(str(exc)) from exc
            end = tuple(scene["path"][-1])
            start = tuple(scene["path"][0])
            if (start, end) not in ending_crops:
                target = directory / f"faces-{start[0]}-{start[1]}-{end[0]}-{end[1]}.png"
                save_face_pair(pictures, start, end, size[1], pitch, target)
                ending_crops[start, end] = target
            for eating in (True, False):
                reading = dict(scene, eating=eating)
                candidates.append(dict(scene=reading, replies=[n], reasons=[]))
        except PictureError as exc:
            tracking_failure = str(exc)
            break
        except RejectedReading as exc:
            candidates.append(dict(scene=None, error=None, reasons=[str(exc)], replies=[n]))
    votes = ordered_map(client, lambda job: score_options(client, EATING, ["Yes", "No"], job[1],
                                                          position=dict(position, stage="eating", start=list(job[0][0]),
                                                                        end=list(job[0][1]))),
                        list(ending_crops.items()))
    endings = dict(zip(ending_crops, votes, strict=True))
    candidates = merge(candidates, "replies")
    score(candidates, lambda scene: math.fsum(frame_errors(scene, frames)))
    index, audit = select(candidates, support_field="replies")
    failure = audit["failure"]
    if tracking_failure:
        failure = tracking_failure
        index = None
    selected = candidates[index] if index is not None else dict(scene=None, error=None)
    return dict(prompt=prompts, grid=dict(size=size, pitch=pitch), objects=objects, scores=scores, replies=replies,
                ending_scores=[dict(start=list(k[0]), cell=list(k[1]), **v) for k, v in endings.items()],
                candidates=candidates, selection=index, scene=selected["scene"], error=selected["error"], failure=failure)
