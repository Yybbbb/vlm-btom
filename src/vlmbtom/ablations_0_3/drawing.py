"""Draw every picture of a trial from a scene of its task, for render and compare; and each trial's true scene.

draw(task, trial, scene) returns one drawing per picture the trial shows, in the order shown (trial["images"]), then
one per question picture (trial["question_images"]; only baker1 has one). real_pictures(task, trial) returns the
trial's real pictures in the same order and form, to compare with:

- wu1, wu2: RGB frames, by the Wu drawer (scene_reading/wu/render.py).
- baker1: RGB steps and the RGB question picture, by the code that drew the stimuli (tasks/baker_pictures.py), as the
  baker1 scene reader draws them (the face eats in the last step exactly when scene["eating"]). The scene is first put
  in the order the stimuli were drawn in (canonical_campus), so the drawing depends on what the scene says, not on
  the order of its lists.
- aboody1, aboody2: the scene readers' drawings (scene_reading/aboody1/render.py, scene_reading/aboody2/render.py), class
  pictures ("L" images of class numbers) on the grid measured in the real picture; the real picture is classified into
  the same classes. aboody1: 0 field or background, 1 egg, 2 prize ring, 3 arrow. aboody2: 0 sea or anything else,
  1 island, 2 beach, 3 ship, 4 map off the route, 5 map on the route (MAP_ON_ROUTE, below). They cannot be compared in
  RGB.

The aboody2 route. The scene says only whether the route goes to the map (fetched_map); the route's curve is not in
the scene (the curves are drawn by hand, and turned or mirrored from picture to picture), and the dashes are about a
pixel wide, so no curve drawn from the scene follows them: drawn as straight legs or as quarter curves between the
stops, the wrong route scored lower than the true one in 8 to 11 of the 18 trials. What the scene does give, the
route's stops, is drawn: the map is drawn as MAP_ON_ROUTE when the route goes to it. In the real picture the map is
MAP_ON_ROUTE when scene_reading/aboody2/pixel_check.py measure says the route goes to the map, and measure says so
whenever the picture's dash pattern (relative to the ship and the beach) is not identical to the direct-route template;
it does not test that the dashes reach the map. The template is the dash pattern of trial_36_20_0X and trial_12_20_0X,
chosen by their IDs as direct routes, so those two trials' real class is set by that choice. Render and compare for the
route is therefore agreement with pixel_check's fixed verdict per picture, not a comparison of the route's pixels.

A scene that cannot be drawn for the trial raises ValueError (or KeyError for a missing field), never a blank picture.
"""
import copy
from functools import lru_cache

import numpy as np
from PIL import Image

from vlmbtom.config import ROOT
from vlmbtom.scene_reading.aboody1 import experiment as egg_reader
from vlmbtom.scene_reading.aboody1.grid import locate
from vlmbtom.scene_reading.aboody1.render import Reconstruction as EggDrawing
from vlmbtom.scene_reading.aboody1.scene import invalid as egg_fault
from vlmbtom.scene_reading.aboody2 import pixel_check
from vlmbtom.scene_reading.aboody2.grid import boundaries
from vlmbtom.scene_reading.aboody2.palette import OBJECT_COLORS
from vlmbtom.scene_reading.aboody2.render import Reconstruction as PirateDrawing
from vlmbtom.scene_reading.aboody2.scene import invalid as pirate_fault
from vlmbtom.scene_reading.baker1.evaluation import reference_fields
from vlmbtom.scene_reading.rules import check_truck_scene
from vlmbtom.scene_reading.wu import render as wu_render
from vlmbtom.tasks import aboody, baker_pictures
from vlmbtom.tasks.baker import CUISINES

TASKS = ("wu1", "wu2", "baker1", "aboody1", "aboody2")
# aboody2 classes of the map: the pirate drawing's class of the map (its palette order from 1), and the map on the route.
MAP_CLASS = list(OBJECT_COLORS).index("map") + 1
MAP_ON_ROUTE = len(OBJECT_COLORS) + 1


def _rgb(path):
    """Return the picture at path (relative to the project root, or absolute) as an RGB image."""
    with Image.open(ROOT / path) as image:
        return image.convert("RGB")


def _paths(trial):
    """Return the paths of the pictures trial shows, then of its question pictures."""
    return [*trial["images"], *trial.get("question_images", ())]


def _require_frames(trial, count, what):
    """Raise ValueError unless the trial shows count pictures (what names the scene's per-picture field)."""
    if count != len(trial["images"]):
        raise ValueError(f"the scene has {count} {what} but trial {trial['id']} shows {len(trial['images'])} pictures")


@lru_cache
def _arrow_template():
    """Return the path of the aboody1 instruction picture whose arrow the egg drawing stamps."""
    return egg_reader.context(aboody.load("aboody1"), None)


def _egg_drawing(trial):
    """Return the aboody1 drawing (scene_reading/aboody1/render.py) on the grid measured in trial's picture."""
    image = _rgb(trial["images"][0])
    return EggDrawing(image, locate(image), _arrow_template())


def _with_route(classes, to_map):
    """Return the aboody2 class picture with the map as MAP_ON_ROUTE when to_map, else unchanged."""
    classes = np.array(classes)
    if to_map:
        classes[classes == MAP_CLASS] = MAP_ON_ROUTE
    return Image.fromarray(classes)


def canonical_campus(scene):
    """Return a copy of the baker1 scene in the order the stimuli were drawn in, which baker_pictures reads by position.

    In every baker1 stimulus the trucks are listed Korean, Lebanese, Mexican (truck i is drawn with the letter
    'KLM'[i]), a truck that is not on the campus has no cell and is not drawn, and the Korean truck stands on the
    first parking spot (the question picture draws the first truck and puts the "?" on the second spot). So the trucks
    are put in that order, a cuisine the scene does not list taking no cell, and the Korean truck's spot first. Raise
    ValueError when the scene admits no such order: a cuisine listed twice, or no Korean truck on a parking spot. The
    scene must pass rules.check_truck_scene."""
    cells = {}
    for truck in scene["trucks"]:
        if truck["cuisine"] in cells:
            raise ValueError(f"the {truck['cuisine']} truck is listed twice")
        cells[truck["cuisine"]] = truck["cell"]
    korean = cells.get("Korean")
    if korean is None:
        raise ValueError('a baker1 scene needs the Korean truck on a parking spot: the stimuli draw it on the first '
                         'spot and the question picture puts the "?" on the other one')
    spots = [list(korean), *(list(spot) for spot in scene["parking_spots"] if tuple(spot) != tuple(korean))]
    return copy.deepcopy(dict(scene, trucks=[dict(cuisine=c, cell=cells.get(c)) for c in CUISINES],
                              parking_spots=spots))


def _draw_wu(task, trial, scene):
    _require_frames(trial, len(scene["frames"]), "frames")
    return wu_render.draw(scene, int(task[-1]))


def _draw_baker(trial, scene):
    check_truck_scene(scene)
    if type(scene.get("eating")) is not bool:
        raise ValueError("a baker1 scene needs eating, true or false, to draw its last step")
    scene = canonical_campus(scene)
    last = len(scene["path"]) - 1
    _require_frames(trial, last + 1, "path cells")
    # The face eats in the last step exactly when scene["eating"], as baker1's reader.frame_errors draws it.
    steps = [baker_pictures.truck_step(scene, i, eating=scene["eating"] if i == last else False) for i in range(last + 1)]
    questions = [baker_pictures.truck_question(scene) for _ in trial.get("question_images", ())]
    return [*steps, *questions]


def _draw_eggs(trial, scene):
    drawing = _egg_drawing(trial)
    reasons = egg_fault(scene, drawing.axes)
    if reasons:
        raise ValueError(f"cannot draw the egg scene: {', '.join(reasons)}")
    return [Image.fromarray(drawing.render(scene))]


def _draw_pirates(trial, scene):
    image = _rgb(trial["images"][0])
    drawing = PirateDrawing(image, boundaries(image))
    xs, ys = drawing.axes
    if (scene["width"], scene["height"]) != (len(xs) - 1, len(ys) - 1):
        raise ValueError(f"the scene's {scene['width']} by {scene['height']} grid is not the picture's "
                         f"{len(xs) - 1} by {len(ys) - 1} grid")
    # The pirate drawing takes the reader's form of the scene, as rules.check_pirate_scene builds it.
    reading = dict(island=[*scene["land"], scene["beach"]], beach=scene["beach"], ship=scene["ship"], map=scene["map"],
                   via_map=scene["fetched_map"])
    reason = pirate_fault(reading, drawing.axes)
    if reason:
        raise ValueError(f"cannot draw the pirate scene: {reason}")
    return [_with_route(drawing.draw(reading), scene["fetched_map"])]


def draw(task, trial, scene):
    """Return the drawings of every picture of trial from scene, a scene of task, in the order of real_pictures.

    scene should have passed its task's rules (scene_reading/rules.py RULES); draw checks only what it needs to draw
    (baker1 applies check_truck_scene). Raise ValueError for an unknown task or a scene that cannot be drawn for this
    trial: fields out of range, not one value per picture shown, or a drawing of another size than the trial's
    picture. Raise KeyError for a missing field."""
    if task in ("wu1", "wu2"):
        drawings = _draw_wu(task, trial, scene)
    elif task == "baker1":
        drawings = _draw_baker(trial, scene)
    elif task == "aboody1":
        drawings = _draw_eggs(trial, scene)
    elif task == "aboody2":
        drawings = _draw_pirates(trial, scene)
    else:
        raise ValueError(f"no drawer for task {task!r}; drawers exist for {', '.join(TASKS)}")
    paths = _paths(trial)
    if len(drawings) != len(paths):
        raise ValueError(f"{len(drawings)} drawings for the {len(paths)} pictures of trial {trial['id']}")
    for index, (drawing, path) in enumerate(zip(drawings, paths)):
        with Image.open(ROOT / path) as picture:
            if drawing.size != picture.size:
                raise ValueError(f"the scene draws picture {index} of trial {trial['id']} at {drawing.size}, "
                                 f"but the picture is {picture.size}")
    return drawings


def real_pictures(task, trial):
    """Return the real pictures of trial in the order and form draw returns: RGB images for wu1, wu2 and baker1 (the
    shown pictures, then baker1's question picture), and for aboody1 and aboody2 the one picture classified into the
    drawing's classes ("L" image; for aboody2 with the route measured from its dash pixels). Raise ValueError for an
    unknown task."""
    if task in ("wu1", "wu2", "baker1"):
        return [_rgb(path) for path in _paths(trial)]
    if task == "aboody1":
        return [Image.fromarray(_egg_drawing(trial).target)]
    if task == "aboody2":
        image = _rgb(trial["images"][0])
        axes = boundaries(image)
        return [_with_route(PirateDrawing(image, axes).observed, pixel_check.measure(image, axes)["via_map"])]
    raise ValueError(f"no drawer for task {task!r}; drawers exist for {', '.join(TASKS)}")


def true_scene(task, trial):
    """Return a copy of trial's true scene in task's scene layout, from the truth the task loader gives the trial.

    wu1, wu2: the truth is a Wu scene already (tasks/wu.py truth). baker1: the truth's map, trucks and path, and
    eating as the stimuli show it (baker1 evaluation's reference_fields). aboody1: the truth is an egg scene already.
    aboody2: the truth's picture. Raise ValueError for an unknown task and KeyError for a missing field."""
    truth = trial["truth"]
    if task in ("wu1", "wu2"):
        keys = ("grid", "walls", "goal", "frames", "boxes", "box_tracks", "red_path", "blue_path", "display")
        scene = {key: truth[key] for key in keys}
    elif task == "baker1":
        scene = dict(size=truth["size"], buildings=truth["buildings"], parking_spots=truth["parking_spots"],
                     trucks=[dict(cuisine=t["cuisine"], cell=t["cell"]) for t in truth["trucks"]], path=truth["path"],
                     eating=reference_fields(truth)["eating"])
    elif task == "aboody1":
        scene = {key: truth[key] for key in ("choice", "left", "right")}
    elif task == "aboody2":
        scene = truth["picture"]
    else:
        raise ValueError(f"no scene layout for task {task!r}; true scenes exist for {', '.join(TASKS)}")
    return copy.deepcopy(scene)
