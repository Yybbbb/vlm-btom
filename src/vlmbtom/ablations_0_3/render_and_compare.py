"""Render and compare (component 3) as an ablation: each reading's translated scene (scene_translation.py) is compared
with its trial, and how closely they match gives the reading's weight. No requests.

Two things can be compared:
- pictures: every picture is drawn from the translated scene (drawing.draw) and each drawing compared with the trial's
  real picture (drawing.real_pictures);
- scenes: the translated scene against a reference scene, leaf by leaf, with the built-in grader's comparison
  (translation_grader.compare: the unordered lists matched by a minimum-cost assignment, the given leaves left out).
  The reference is the consensus of the trial's readings in the other formats, or, as an oracle ceiling, the trial's
  true scene (drawing.true_scene). The project's hand-written pixel decoders give the true scene itself (the Wu truth
  is decoded from the pictures, tasks/wu.py truth; aboody2's pixel_check.measure equals the true scene in all 18
  trials), and baker1 and aboody1 have none, so there is no separate decoder row.

A row is one design: one choice for each dimension below. The two default designs are pictures and scenes; every
other row changes one dimension of one of them, and the row's name says which. Rows are made for each translation
mode separately: the ablation render_and_compare_<mode> (one_request, grouped) adds the rows
render_and_compare_<mode>_<design>, from the mode's translations.

| Design | Compared | Reference | Metric | Strictness | Grouping | Pictures | Weight | Normalized | Blanks | Filled-in |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pictures | pictures | | task metric | exact | | all | exp, tau 1 | within format | wrong | counted |
| pictures_changed_pixels | | | changed pixels | | | | | | | |
| pictures_tolerant | | | | 2 pixels | | | | | | |
| pictures_key_pictures | | | | | | key | | | | |
| pictures_tau_0.25 | | | | | | | exp, tau 0.25 | | | |
| pictures_tau_4 | | | | | | | exp, tau 4 | | | |
| pictures_rank | | | | | | | rank | | | |
| pictures_best_only | | | | | | | best only | | | |
| pictures_across_trial | | | | | | | | across the trial | | |
| pictures_blanks_left_out | | | | | | | | | left out | |
| pictures_stated_only | | | | | | | | | | stated only |
| scenes | scenes | consensus | matching leaves | exact | pooled | | exp, tau 1 | within format | wrong | counted |
| scenes_oracle_true_scene | | true scene | | | | | | | | |
| scenes_cell_distance | | | cell distance | | | | | | | |
| scenes_tolerant | | | | 1 cell | | | | | | |
| scenes_per_part | | | | | per part | | | | | |
| scenes_blanks_left_out | | | | | | | | | left out | |
| scenes_stated_only | | | | | | | | | | stated only |

(An empty cell is the default design's value.)

Pictures. The task metric is the drawer check's: rgb_error for wu1, wu2 and baker1, class_error for aboody1 and aboody2
(scene_reading/comparison.py); changed pixels is the fraction of pixels whose colour (or class) differs. Tolerant: a
pixel counts only where the other picture has no pixel of the same colour (or class) within TOLERANCE_PIXELS pixels
(Chebyshev), in either direction; the task metric is then taken over those pixels alone. A reading's error is the mean
over the pictures used: all the trial's pictures (baker1's question picture included), or its key pictures, the
pictures at which the agent's leaves (translation_grader.AGENT_PATH: Wu the blue player, the boxes and the held box;
baker1 the student's cell) differ from the previous picture's in the consensus of all the trial's translated scenes
(every format voting), or are blank there, and the last picture (aboody1 and aboody2: their one picture). The
translation parts are not separable in pixels (walls, boxes and players share the grid), so a picture row has no
grouping.

Scenes. Each leaf of the reference is compared with the matched leaf of the translated scene, the leaves the request
gives away (translation_grader.GIVEN) left out, and so is every leaf the consensus has no value for. Matching leaves:
the error is one minus the share of the compared leaves that match (a missing or an extra leaf does not match).
Tolerant: a cell within TOLERANCE_CELLS of the reference's cell (Manhattan) matches. Cell distance: the mean over the
cell leaves of the Manhattan distance, and the grid's span (the largest distance between two of its cells; the grid
size is given in every request) for a cell that is missing, extra, null on one side only, or blank and counted wrong;
other leaves are not in it. A baker1 building's size (NOT_CELLS) is an extent, not a cell: it is compared exactly and
is not in the cell distance. Per part: the error of each part of scene_translation.GROUPS, averaged equally over the
parts with a compared leaf.

The consensus of a reading is the leaf-wise weighted majority over the translated scenes of the trial's other formats,
the reading's own format left out (so a misread its format's readings share never confirms itself). Each format votes
with total weight one, each of its n readings with a translated scene 1/n, as the main model mixes the formats with
equal weights (ADR 0001). At each leaf the value with the most weight among the scenes that give one wins (a tie gives
no value); an unordered list holds each item that scenes with more than half the weight of the scenes giving the list
contain (an item with a blank leaf does not vote; aboody1 eggs are items by their cell, numbered again after). Leaves
are compared in the grader's form (translation_grader.graded_form: aboody1 eggs by position, the prize as its egg's
cell).

Blanks (leaves the translation tags blank). Wrong: a blank leaf does not match, and a picture it appears in costs
max(worst, best + floor) (blank_costs): worst and best the largest and smallest errors under the row's measure among the
readings of the reading's format drawn at that picture, and the floor the format's smallest positive excess of a drawn
reading over the best at its picture, at any picture of the trial. So a blank costs more than the best drawn reading of
its format there, on the scale of the format's misreads, even where a true scene does not redraw exactly (aboody); it
ties a correct value only where a drawn misread of the format comes closer to the real picture than that value. The cost
comes from the format's own readings, except when they show no excess: the floor is then the trial's smallest positive
excess (each within its own format at its picture), and 1 when there is none, so the cost can depend on other formats,
but the format's weights within the format do not (its errors are then the mean of its best errors plus the floor times
a share of blank pictures). In pictures_across_trial, which compares errors between formats, the floor is instead the
trial's smallest positive excess of a drawn reading over the trial's best drawn reading at its picture (every format's),
on the scale of the differences that row compares, and 1 when there is none; with the floor 1, the row's weights do not
depend on its size when every format with a reading compared is compared at the same pictures or the trial's best error
is the same at every picture (one picture, as in aboody1 and aboody2, or every drawn reading perfect), and otherwise
can. A picture none of the format's readings is drawn at is left out for the format's readings, so an omission all of a
format's readings share cancels (ADR 0002); when that leaves the format nothing compared (the omitted leaves appear in
every picture used, as any blank of aboody1 and aboody2 does), the format is kept at equal weights (below). Left out:
the leaf, or the pictures it appears in, are not compared. A leaf appears in the pictures that draw it: Wu frames/t and
display/t in picture t; baker1 path/k in pictures k to the last (each picture draws the path so far) and the question
picture when k is 0, eating in the last picture; anything else in every picture. So one early baker1 path blank leaves
only the pictures before it in the blanks-left-out row. To draw the pictures a blank does not appear in, the pictures it
does appear in are given the values of the nearest picture it does not (Wu: that picture's frame and display entries;
baker1: the path stays at the last step before the first blank, eating false); their drawings are never compared. A
stand-in never rescues a reading: first the reading's stated values are drawn with every blank given a wildcard value
that breaks no drawing rule by itself (stated_fault, WILDCARDS; a baker1 path's blanks are filled through the walkable
cells, complete_path), and if the drawer still refuses the scene, no values in the blanks make it drawable and the
reading is undrawable, as it is without the blanks. A blank aboody2 land cell could join the island, so with one a
disconnected island is not decided; a baker1 building with a blank value is left out of this check. Filled-in: counted
as written, or stated only, a filled-in leaf then treated as blank.

Error to weight, within a trial only (errors are never compared across trials), from the errors of the weighable
readings (a reading with an error and a posterior) normalized together, a format's (within format) or the trial's
(across the trial): exp(-(e - e_min) / (tau * s)), e_min and s the smallest and the standard deviation of those errors
(equal weights when s is 0), at every tau in TAUS; rank, w = n + 1 - rank (the smallest error ranked 1, ties sharing
their mean rank) among those n readings; best only, the reading(s) with the smallest error among them, the others left
out. Normalized within a format: the reweighting's renormalization over the format's readings, the formats mixed with
equal mass as in the main model. Across the trial: a format's mass in the mixture is proportional to the mean weight of
its weighed readings, renormalized over the formats that have one, and is shared among its readings in proportion to
their weights; with equal errors every format then has equal mass, whatever its number of readings, and the row is the
main model's. In the picture rows normalized within a format that use all pictures (every picture row but
pictures_key_pictures and pictures_across_trial), another format's readings never change a format's weights; the scene
rows (compared with the consensus of the other formats), pictures_key_pictures (key pictures from every format's
consensus) and pictures_across_trial (the trial's smallest error, spread and blank floor) can.

A format none of whose readings with a posterior has an error in a trial, its readings having nothing compared (in the
blanks-as-wrong picture rows, stated only included, that is all of the format's drawable readings or none of them: a
reading has nothing compared only when no reading of its format is drawn at any picture used), is kept rather than
dropped, so that a selective format is not punished (ADR 0002). Within a format: its readings with a posterior and
nothing compared get equal weights under every mapping, and the format its equal mass, as in the main model. Across the
trial: its mass is the mean of the masses of the trial's formats that have a weighed reading, shared equally among those
readings, so it neither gains nor loses against them; when no format of the trial has one, every kept format has equal
mass and the row is the main model's. Its undrawable and untranslated readings stay out. Where a format's readings with
nothing compared sit beside compared ones (blanks left out, the scene rows), they are left out, as those rows mean. Each
row's counts give the (trial, format) pairs kept so (kept_formats) and their readings (kept_readings).

A reading without a translated scene, whose drawing raises (drawing.draw: a scene breaking the task's rules, or of the
wrong size; or stated values that no values in the blanks make drawable), with nothing left to compare (but in a kept
format, above), or without a posterior has no weight in that row; it is never given a neutral one. Each row's counts of
these are saved. With the rule check run in the same invocation, the pictures and scenes rows each combine with every
one of the rule check's six weightings (reweighting.rule_check_combinations).

The translations are refused, with the command that makes them, when they are missing, of other trials, of other
run_task readings, or of other reading texts (each record's text_sha256 against the main model's reading texts).
"""
import copy
import itertools
import json
import math
from collections import Counter, deque
from fractions import Fraction
from statistics import mean, pstdev
from typing import NamedTuple

import numpy as np

from vlmbtom.ablations_4_7.saved import bayesian_rows, readings
from vlmbtom.scene_reading.aboody2.scene import invalid as pirate_fault
from vlmbtom.scene_reading.comparison import class_error, rgb_error
from vlmbtom.scene_reading.rules import _walkable, check_truck_scene
from vlmbtom.tasks.aboody import ENTRANCE, ENTRANCE_NODE, FIELD_HEIGHT, FIELD_WIDTH
from vlmbtom.tasks.baker import CUISINES, PARKING_SPOTS

from . import report
from .drawing import canonical_campus, draw, real_pictures, true_scene
from .reading_weights import weighted_rows
from .reweighting import COUNTINGS, EPSILONS, mixture_weights, reweighted
from .scene_translation import MODES, STAGE, WU_TASKS, _join, _layout_at, derived, group_of, matches, text_hash, written
from .translation_grader import GIVEN, GRADED_LAYOUTS, Leaf, compare, graded_form, plain

CHECK = "render_and_compare"
# One ablation per translation mode.
ABLATIONS = tuple(f"{CHECK}_{mode}" for mode in MODES)
CLASS_TASKS = ("aboody1", "aboody2")
TAUS = (0.25, 1, 4)
TOLERANCE_PIXELS = 2
TOLERANCE_CELLS = 1
# Pairs of the grader's form that are not cells: compared exactly, and not in the cell distance.
NOT_CELLS = {"baker1": ("buildings/*/size",)}
# The drawings made of each translated scene: blanks as written (their pictures not drawn from the reading), and only
# stated values (filled-in leaves as blanks).
DRAWINGS = ("as_written", "stated_only")
# Why a reading has no weight in a row, in the order they are tested.
REASONS = ("no_translated_scene", "undrawable", "nothing_compared", "no_posterior", "not_best")
# A leaf or list the consensus has no value for (never a value of a scene).
NO_CONSENSUS = "\x00no consensus"
# The across-trial rows mix all the trial's readings as this one format.
ALL_READINGS = "all_readings"


class Design(NamedTuple):
    """One render-and-compare row: a choice for each dimension (None where the dimension does not apply)."""

    compared: str        # "pictures" or "scenes"
    reference: object    # scenes: "consensus" or "true_scene"
    metric: str          # pictures: "task" or "changed_pixels"; scenes: "matching_leaves" or "cell_distance"
    strictness: str      # "exact" or "tolerant"
    grouping: object     # scenes: "pooled" or "per_part"
    pictures: object     # pictures: "all" or "key"
    mapping: str         # "exp", "rank" or "best_only"
    tau: object          # exp: tau
    normalization: str   # "within_format" or "across_trial"
    blanks: str          # "wrong" or "left_out"
    filled_in: str       # "counted" or "stated_only"


PICTURES = Design("pictures", None, "task", "exact", None, "all", "exp", 1, "within_format", "wrong", "counted")
SCENES = Design("scenes", "consensus", "matching_leaves", "exact", "pooled", None, "exp", 1, "within_format", "wrong",
                "counted")
DESIGNS = {
    "pictures": PICTURES,
    "pictures_changed_pixels": PICTURES._replace(metric="changed_pixels"),
    "pictures_tolerant": PICTURES._replace(strictness="tolerant"),
    "pictures_key_pictures": PICTURES._replace(pictures="key"),
    **{f"pictures_tau_{tau:g}": PICTURES._replace(tau=tau) for tau in TAUS if tau != PICTURES.tau},
    "pictures_rank": PICTURES._replace(mapping="rank", tau=None),
    "pictures_best_only": PICTURES._replace(mapping="best_only", tau=None),
    "pictures_across_trial": PICTURES._replace(normalization="across_trial"),
    "pictures_blanks_left_out": PICTURES._replace(blanks="left_out"),
    "pictures_stated_only": PICTURES._replace(filled_in="stated_only"),
    "scenes": SCENES,
    "scenes_oracle_true_scene": SCENES._replace(reference="true_scene"),
    "scenes_cell_distance": SCENES._replace(metric="cell_distance"),
    "scenes_tolerant": SCENES._replace(strictness="tolerant"),
    "scenes_per_part": SCENES._replace(grouping="per_part"),
    "scenes_blanks_left_out": SCENES._replace(blanks="left_out"),
    "scenes_stated_only": SCENES._replace(filled_in="stated_only"),
}
# The designs combined with the rule check.
COMBINED = ("pictures", "scenes")


def row_names(ablation):
    """Return the rows of a render-and-compare ablation (ABLATIONS), one per design."""
    return tuple(f"{ablation}_{design}" for design in DESIGNS)


def combined_rows(ablation):
    """Return the rows of ablation that combine with the rule check."""
    return tuple(f"{ablation}_{design}" for design in COMBINED)


def combination_names(ablation):
    """Return the rows of the rule check combined with ablation: rule_check_<counting>_eps_<epsilon>_and_<row>."""
    return tuple(f"rule_check_{counting}_eps_{epsilon:g}_and_{row}" for counting in COUNTINGS for epsilon in EPSILONS
                 for row in combined_rows(ablation))


# Pictures.

def _packed(rgb):
    """Return an RGB array's colours as one integer per pixel."""
    rgb = rgb.astype(np.int32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def _found(values, other, radius=TOLERANCE_PIXELS):
    """Return, per pixel of values, whether other has a pixel of the same value within radius pixels (Chebyshev)."""
    height, width = values.shape
    padded = np.full((height + 2 * radius, width + 2 * radius), -1, dtype=np.int64)
    padded[radius:radius + height, radius:radius + width] = other
    found = np.zeros(values.shape, dtype=bool)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            found |= padded[dy:dy + height, dx:dx + width] == values
    return found


def picture_measures(task, real, drawn, tolerant=False):
    """Return the measures of one drawing against its real picture: task (rgb_error, or class_error for aboody1 and
    aboody2), changed_pixels (the fraction of pixels that differ) and, if tolerant, tolerant (the task metric over the
    pixels whose colour or class the other picture has nowhere within TOLERANCE_PIXELS pixels, in either direction)."""
    observed, drawing = np.asarray(real), np.asarray(drawn)
    if observed.shape != drawing.shape:
        raise ValueError(f"a drawing of shape {drawing.shape} for a picture of shape {observed.shape}")
    classes = task in CLASS_TASKS
    differ = observed != drawing if classes else (observed != drawing).any(axis=2)
    if classes:
        value = class_error(observed.astype(np.int64), drawing.astype(np.int64))
    else:
        value = rgb_error(real, drawn)
    measures = dict(task=value, changed_pixels=float(differ.mean()))
    if not tolerant:
        return measures
    rows, columns = np.nonzero(differ)
    if not len(rows):
        measures["tolerant"] = 0.0
        return measures
    # A pixel equal in both pictures always matches; one that differs can only find its match within the radius, so
    # the box of the differing pixels widened by the radius holds every unmatched pixel and what it is matched against.
    top, left = max(rows.min() - TOLERANCE_PIXELS, 0), max(columns.min() - TOLERANCE_PIXELS, 0)
    bottom, right = rows.max() + TOLERANCE_PIXELS + 1, columns.max() + TOLERANCE_PIXELS + 1
    first, second = observed[top:bottom, left:right], drawing[top:bottom, left:right]
    if classes:
        first, second = first.astype(np.int64), second.astype(np.int64)
        unmatched = ~(_found(first, second) & _found(second, first))
        ink = np.count_nonzero(observed.astype(np.int64) | drawing.astype(np.int64))
        measures["tolerant"] = float(np.count_nonzero(unmatched) / ink)
        return measures
    unmatched = ~(_found(_packed(first), _packed(second)) & _found(_packed(second), _packed(first)))
    squared = ((first.astype(np.int64) - second.astype(np.int64)) ** 2).sum(axis=2)
    measures["tolerant"] = float((squared * unmatched).sum() / (differ.size * 3 * 255 ** 2))
    return measures


def touched_pictures(task, paths, shown, questions):
    """Return the indices (in drawing.draw's order) of the pictures that draw the leaves at paths (leaf paths of the
    task's layout): Wu frames/t and display/t picture t; baker1 path/k pictures k to the last shown and, for k = 0, the
    question pictures, eating the last shown picture; any other leaf every picture."""
    every = set(range(shown + questions))
    touched = set()
    for path in paths:
        parts = path.split("/")
        if task in WU_TASKS and parts[0] in ("frames", "display") and len(parts) > 1:
            touched.add(int(parts[1]))
        elif task == "baker1" and parts[0] == "path" and len(parts) > 1:
            step = int(parts[1])
            touched.update(range(step, shown))
            if step == 0:
                touched.update(range(shown, shown + questions))
        elif task == "baker1" and path == "eating":
            touched.add(shown - 1)
        else:
            return every
    return touched


def _stand_in(task, scene, treated, touched, shown):
    """Return a copy of scene (the translator's layout) in which the touched pictures, whose drawings are not
    compared, hold values that let the other pictures be drawn: Wu the frame and display entries of the nearest
    untouched picture (the earlier on a tie); baker1 the path held at the step before the first treated step, and
    eating false when it is treated. treated holds the paths treated as blank."""
    scene = copy.deepcopy(scene)
    if task in WU_TASKS:
        kept = [t for t in range(shown) if t not in touched]
        for t in sorted(touched):
            nearest = min(kept, key=lambda k: (abs(k - t), k))
            scene["frames"][t] = copy.deepcopy(scene["frames"][nearest])
            scene["display"][t] = copy.deepcopy(scene["display"][nearest])
    elif task == "baker1":
        steps = [int(path.split("/")[1]) for path in treated if path.startswith("path/")]
        if steps:
            first = min(steps)
            scene["path"][first:] = [list(scene["path"][first - 1]) for _ in range(shown - first)]
        if "eating" in treated:
            scene["eating"] = False
    return scene


# Stated values. Before any stand-in, a reading's stated values are drawn with every treated (blank) value replaced
# by a wildcard value that breaks no drawing rule by itself: if the drawer still refuses the scene, no values in the
# blanks make it drawable, and the reading is undrawable, as it is without the blanks.

def _treated(key, treated):
    """Return whether the value at key, or a value under it or above it, is among the treated (blank) paths."""
    return any(path == key or path.startswith(key + "/") or key.startswith(path + "/") for path in treated)


def _nulled(scene, treated):
    """Return a copy of scene (the translator's layout) with the value at every treated path null."""
    scene = copy.deepcopy(scene)
    for path in treated:
        *head, last = path.split("/")
        place = scene
        for key in head:
            if not isinstance(place, (dict, list)):
                break
            place = place[int(key)] if isinstance(place, list) else place[key]
        if isinstance(place, list):
            place[int(last)] = None
        elif isinstance(place, dict):
            place[last] = None
    return scene


def _is_pair(value):
    return isinstance(value, list) and len(value) == 2 and all(type(n) is int for n in value)


def _free(cells, taken, default):
    """Return the first of cells (in their order) not in taken, as a list, or default when every one is."""
    return next((list(cell) for cell in cells if tuple(cell) not in taken), default)


def _route(cells, start, end):
    """Return the shortest route of single steps from start to end through cells (both ends included), or None."""
    if start == end:
        return [start]
    previous, queue = {start: None}, deque([start])
    while queue:
        x, y = queue.popleft()
        for cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if cell in cells and cell not in previous:
                previous[cell] = (x, y)
                if cell == end:
                    route = [end]
                    while previous[route[-1]] is not None:
                        route.append(previous[route[-1]])
                    return route[::-1]
                queue.append(cell)
    return None


def complete_path(path, cells):
    """Return a baker1 path (cells, None for a blank step) with every blank step filled so that it moves by single
    steps through cells (the walkable cells), pauses allowed, and None; or None and why no cells in its blanks make it
    valid under rules.check_truck_scene: a stated step that is not a walkable cell, or two stated steps i < j farther
    apart through the walkable cells than the j - i single steps between them."""
    stated = []
    for k, cell in enumerate(path):
        if cell is None:
            continue
        if not _is_pair(cell):
            return None, f"ValueError: the stated path step {k} is not a cell: {cell}"
        if tuple(cell) not in cells:
            return None, f"ValueError: the stated path step {k}, {cell}, is not a walkable cell"
        stated.append((k, tuple(cell)))
    if not stated:
        start = min(cells, key=lambda cell: (cell[1], cell[0]), default=None)
        return ([list(start)] * len(path), None) if start else (None, "ValueError: no walkable cell for the path")
    filled = [list(stated[0][1])] * (stated[0][0] + 1) + [None] * (len(path) - stated[0][0] - 1)
    for (i, first), (j, second) in zip(stated, stated[1:]):
        route = _route(cells, first, second)
        if route is None or len(route) - 1 > j - i:
            apart = "not joined by walkable cells" if route is None else \
                f"{len(route) - 1} single steps apart on the walkable cells, more than the {j - i} the path takes"
            return None, (f"ValueError: invalid step in path: the stated steps {i}, {list(first)}, and {j}, "
                          f"{list(second)}, are {apart}")
        for k in range(i + 1, j + 1):
            filled[k] = list(route[min(k - i, len(route) - 1)])
    for k in range(stated[-1][0] + 1, len(path)):
        filled[k] = list(stated[-1][1])
    return filled, None


def _neighbour(cell, width, height):
    """Return a neighbour of cell inside the width by height grid (one outside it when there is none)."""
    x, y = cell
    inside = [[a, b] for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if 0 <= a < width and 0 <= b < height]
    return inside[0] if inside else [x + 1, y]


def _wu_wildcards(scene, truth, treated):
    """Return a Wu scene (the translator's layout) with wildcard values for scene's nulls: the grid given in the
    request (the true grid), any cell inside it for the goal and the players, a neighbour inside the grid for a wall's
    blank cell (a wall with no stated cell left out), no held box for a blank held list and a box of its frame for a
    blank held box, and boxes that keep every frame's number of boxes the same, contain the frame's held boxes and
    differ from one another as the stated boxes allow (where no number fits, the stated boxes alone break the rule)."""
    grid = scene["grid"] if isinstance(scene["grid"], dict) else dict(width=None, height=None)
    width = truth["grid"]["width"] if grid["width"] is None else grid["width"]
    height = truth["grid"]["height"] if grid["height"] is None else grid["height"]
    inside = [(x, y) for y in range(height) for x in range(width)] if type(width) is type(height) is int else []
    walls = []
    for wall in scene["walls"] if isinstance(scene["walls"], list) else []:
        stated = [cell for cell in wall if cell is not None] if isinstance(wall, list) else []
        if len(stated) == 2:
            walls.append(wall)
        elif stated:
            walls.append([stated[0], _neighbour(stated[0], width, height)])
    shown = len(truth["frames"])
    frames = [dict(frame) if isinstance(frame, dict) else dict(red=None, blue=None, boxes=None)
              for frame in (scene["frames"] if isinstance(scene["frames"], list) else [None] * shown)]
    display = [dict(entry) if isinstance(entry, dict) else dict(time_left=None, result=None, held=None)
               for entry in (scene["display"] if isinstance(scene["display"], list) else [None] * shown)]
    # The number of distinct box cells every frame is given: the largest least number a frame needs (its stated boxes,
    # with its held boxes when it has blank boxes). A frame that cannot reach it with its blank slots breaks the rule
    # whatever they hold, and with_paths says so.
    count = 0
    for frame, entry in zip(frames, display):
        boxes, held = frame["boxes"], entry["held"] if isinstance(entry["held"], list) else []
        held_cells = {tuple(cell) for cell in held if cell is not None}
        stated = {tuple(cell) for cell in boxes if cell is not None} if isinstance(boxes, list) else set()
        blanks = sum(cell is None for cell in boxes) if isinstance(boxes, list) else math.inf
        least = len(stated) if blanks == 0 else len(stated | held_cells)
        count = max(count, least, 1 if held or (isinstance(boxes, list) and boxes) else 0)
    for frame, entry in zip(frames, display):
        boxes = frame["boxes"]
        held = entry["held"] if isinstance(entry["held"], list) else []
        if not isinstance(boxes, list) or None in boxes:
            known = [cell for cell in boxes if cell is not None] if isinstance(boxes, list) else []
            slots = len(boxes) - len(known) if isinstance(boxes, list) else math.inf
            have = {tuple(cell) for cell in known}
            wanted = [list(cell) for cell in dict.fromkeys(tuple(cell) for cell in held if cell is not None)
                      if cell not in have]
            added = []
            while len(added) < slots and len(have) < count:
                cell = wanted.pop(0) if wanted else _free(inside, have, None)
                if cell is None:
                    added.append([width, 0])
                    break
                added.append(cell)
                have.add(tuple(cell))
            if slots != math.inf:
                added += [(known + added or [[0, 0]])[0]] * (slots - len(added))
            boxes = known + added
        frame.update(red=frame["red"] or [0, 0], blue=frame["blue"] or [0, 0], boxes=boxes)
        entry.update(time_left=0 if entry["time_left"] is None else entry["time_left"],
                     held=[cell if cell is not None else (boxes or [[0, 0]])[0] for cell in held])
    return dict(grid=dict(width=width, height=height), walls=walls, goal=scene["goal"] or [0, 0], frames=frames,
                display=display), None


def _truck_wildcards(scene, truth, treated):
    """Return a baker1 scene with wildcard values for scene's nulls, or None and why no values in them make it
    drawable: the size given in the request (the true size); a building with a blank value left out; the path
    completed through the walkable cells (complete_path); eating false. The trucks: every way of giving the blank
    cuisines the cuisines the scene does not list is tried (at most six), each with blank parking spots the stated
    truck cells and then free walkable cells, a blank truck cell a free parking spot for the Korean truck and no cell
    for the others, and the first that passes rules.check_truck_scene and drawing.canonical_campus is returned (the
    first tried when none does). The ways not tried cannot do better: a truck without a cell breaks no rule, any free
    spot serves the Korean truck, and every stated truck cell must be a spot."""
    size = scene["size"] if _is_pair(scene["size"]) else list(truth["size"])
    buildings = [b for b in scene["buildings"] if isinstance(b, dict) and _is_pair(b["origin"]) and _is_pair(b["size"])
                 ] if isinstance(scene["buildings"], list) else []
    try:
        cells = _walkable(*size, [(*b["origin"], *b["size"]) for b in buildings])
    except ValueError as error:
        return None, f"ValueError: {error}"
    path, fault = complete_path(scene["path"] if isinstance(scene["path"], list) else [None] * len(truth["path"]),
                                cells)
    if fault is not None:
        return None, fault
    listed = [dict(truck) if isinstance(truck, dict) else dict(cuisine=None, cell=None)
              for truck in (scene["trucks"] if isinstance(scene["trucks"], list) else [None] * len(CUISINES))]
    blank = [_treated(f"trucks/{k}/cell", treated) for k in range(len(listed))]
    taken = {tuple(truck["cell"]) for truck, unknown in zip(listed, blank) if not unknown and truck["cell"]}
    spots = scene["parking_spots"] if isinstance(scene["parking_spots"], list) else [None] * PARKING_SPOTS
    known = [spot for spot in spots if spot is not None]
    walkable = sorted(cells, key=lambda cell: (cell[1], cell[0]))
    for _ in range(len(spots) - len(known)):
        known.append(_free([*sorted(taken), *walkable], {tuple(spot) for spot in known}, [0, 0]))
    unnamed = [k for k, truck in enumerate(listed) if truck["cuisine"] is None]
    missing = [cuisine for cuisine in CUISINES if cuisine not in {truck["cuisine"] for truck in listed}]
    if len(missing) < len(unnamed):
        missing += [CUISINES[0]] * (len(unnamed) - len(missing))
    first = None
    for cuisines in itertools.permutations(missing, len(unnamed)):
        trucks = copy.deepcopy(listed)
        for k, cuisine in zip(unnamed, cuisines):
            trucks[k]["cuisine"] = cuisine
        for truck, unknown in zip(trucks, blank):
            if unknown:
                truck["cell"] = _free(known, taken, known[0]) if truck["cuisine"] == "Korean" and known else None
        filled = dict(size=size, buildings=buildings, parking_spots=known, trucks=trucks, path=path,
                      eating=False if scene["eating"] is None else scene["eating"])
        first = first or filled
        try:
            check_truck_scene(filled)
            canonical_campus(filled)
        except ValueError:
            continue
        return filled, None
    return first, None


def _egg_wildcards(scene, truth, treated):
    """Return an aboody1 scene with wildcard values for scene's nulls: the left field for the choice, the constant
    entrance, one egg for a blank egg list, and for each egg a node (the prize's when no stated egg has it, else a new
    one) and a cell in the field that no other egg has; a blank prize the node of an egg no other egg shares."""
    filled = dict(choice=scene["choice"] or "left")
    for side in ("left", "right"):
        field = scene[side] if isinstance(scene[side], dict) else dict(entrance=None, eggs=None, prize_node=None)
        entrance = field["entrance"] if isinstance(field["entrance"], list) else [None] * len(ENTRANCE)
        eggs = [list(egg) if isinstance(egg, list) else [None, None, None]
                for egg in (field["eggs"] if isinstance(field["eggs"], list) else [None])]
        prize = field["prize_node"]
        nodes = [egg[0] for egg in eggs if egg[0] is not None]
        new = max([ENTRANCE_NODE, *(n for n in [prize, *nodes] if type(n) is int)]) + 1
        for egg in eggs:
            if egg[0] is None:
                egg[0], new = (prize, new) if prize is not None and prize not in nodes else (new, new + 1)
                nodes.append(egg[0])
        used = {(egg[1], egg[2]) for egg in eggs if egg[1] is not None and egg[2] is not None}
        for egg in eggs:
            if egg[1] is None or egg[2] is None:
                free = [(x, y) for y in range(FIELD_HEIGHT) for x in range(FIELD_WIDTH) if (x, y) not in used
                        and egg[1] in (None, x) and egg[2] in (None, y)]
                egg[1], egg[2] = free[0] if free else (0 if egg[1] is None else egg[1], 0 if egg[2] is None else egg[2])
                used.add((egg[1], egg[2]))
        if prize is None:
            counts = Counter(egg[0] for egg in eggs)
            prize = next((node for node, number in counts.items() if number == 1), eggs[0][0] if eggs else None)
        filled[side] = dict(entrance=[given if value is None else value for value, given in zip(entrance, ENTRANCE)],
                            eggs=eggs, prize_node=prize)
    return filled, None


def _pirate_wildcards(scene, truth, treated):
    """Return an aboody2 scene with wildcard values for scene's nulls, or None and None when it cannot be decided: the
    grid given in the request (the true grid), no route via the map, no land for a blank land list, the blank land
    cells left out, any cell off the island for the ship and the map, and for the beach the first cell that passes the
    drawer's check (scene_reading.aboody2.scene.invalid, in the reader's form drawing.draw builds), else the first
    cell. Leaving land cells out never breaks a rule but the island's connection, so with blank land cells a
    disconnected island is not decided."""
    width = truth["width"] if scene["width"] is None else scene["width"]
    height = truth["height"] if scene["height"] is None else scene["height"]
    inside = [[x, y] for y in range(height) for x in range(width)] if type(width) is type(height) is int else []
    listed = scene["land"] if isinstance(scene["land"], list) else []
    land = [cell for cell in listed if cell is not None]
    fetched = False if scene["fetched_map"] is None else scene["fetched_map"]
    first = None
    for beach in [scene["beach"]] if scene["beach"] is not None else \
            [cell for cell in inside if cell not in land] or [[0, 0]]:
        island = {tuple(cell) for cell in land if _is_pair(cell)} | ({tuple(beach)} if _is_pair(beach) else set())
        ship, chart = scene["ship"], scene["map"]
        if ship is None:
            ship = _free(inside, island | ({tuple(chart)} if _is_pair(chart) else set()), [width, height])
        if chart is None:
            chart = _free(inside, island | ({tuple(ship)} if _is_pair(ship) else set()), [width, height])
        filled = dict(width=width, height=height, land=land, beach=beach, ship=ship, map=chart, fetched_map=fetched)
        reason = pirate_fault(dict(island=[*land, beach], beach=beach, ship=ship, map=chart, via_map=fetched),
                              (range(width + 1), range(height + 1))) if inside else "no grid"
        if reason is None:
            return filled, None
        if reason == "disconnected island" and len(land) < len(listed):
            return None, None
        first = first or filled
    return first, None


# Each task's wildcard values: (scene with nulls, true scene, treated paths) -> (scene, None) to draw, or (None, why
# no values in the nulls make it drawable), or (None, None) when that cannot be decided.
WILDCARDS = {"wu1": _wu_wildcards, "wu2": _wu_wildcards, "baker1": _truck_wildcards, "aboody1": _egg_wildcards,
             "aboody2": _pirate_wildcards}


def stated_fault(task, trial, scene, treated, cache=None):
    """Return why scene (the translator's layout) cannot be drawn whatever values its treated paths hold, or None:
    the treated values are made null and given wildcard values that break no drawing rule by themselves (WILDCARDS;
    the true scene gives only what every request gives, the grid size and the number of pictures), and the result is
    drawn (drawing.draw), so the drawer's own checks decide. cache is _drawn's."""
    if not treated:
        return None
    filled, fault = WILDCARDS[task](_nulled(scene, treated), true_scene(task, trial), treated)
    if filled is None:
        return fault
    found = _drawn(task, trial, filled, {} if cache is None else cache)
    return None if found["fault"] is None else f"{found['fault']} (in the stated values, whatever the blanks hold)"


def _drawn(task, trial, scene, cache):
    """Return the drawings of scene (the translator's layout) and None, or None and why it cannot be drawn; cached by
    the scene's JSON with its measures."""
    text = json.dumps(scene, sort_keys=True)
    if text not in cache:
        try:
            cache[text] = dict(drawings=draw(task, trial, derived(task, scene)), fault=None, measures={})
        except (ValueError, KeyError) as error:
            cache[text] = dict(drawings=None, fault=f"{type(error).__name__}: {error}", measures={})
    return cache[text]


def _drawing(task, trial, scene, treated, reals, tolerant, cache):
    """Return one drawing record of a scene: the touched pictures (those the treated paths appear in), why it could
    not be drawn (undrawable, or None) and each picture's measures (None for a touched picture). A scene with treated
    paths is undrawable when its stated values are (stated_fault), before any stand-in."""
    shown, total = len(trial["images"]), len(reals)
    touched = touched_pictures(task, treated, shown, total - shown)
    record = dict(touched=sorted(touched), undrawable=None, measures=[None] * total)
    record["undrawable"] = stated_fault(task, trial, scene, treated, cache)
    if record["undrawable"] is not None:
        return record
    if len(touched) == total:
        return record
    found = _drawn(task, trial, _stand_in(task, scene, treated, touched, shown), cache)
    if found["fault"] is not None:
        record["undrawable"] = found["fault"]
        return record
    for t in range(total):
        if t in touched:
            continue
        if t not in found["measures"] or (tolerant and "tolerant" not in found["measures"][t]):
            found["measures"][t] = picture_measures(task, reals[t], found["drawings"][t], tolerant)
        record["measures"][t] = found["measures"][t]
    return record


# Scenes.

def _absent(value):
    return isinstance(value, str) and value == NO_CONSENSUS


def _blank(value):
    return isinstance(value, Leaf) and value.tag == "blank"


def _has_blank(value):
    if isinstance(value, Leaf):
        return value.tag == "blank"
    items = value.values() if isinstance(value, dict) else value
    return any(_has_blank(item) for item in items)


def _without_given(layout, value, path, given):
    """Return a plain value of layout without the given leaves (labels the request gives away) of its objects."""
    if layout.kind == "dict" and isinstance(value, dict):
        return {name: _without_given(field, value[name], _join(path, name), given) for name, field in layout.fields
                if not any(matches(pattern, _join(path, name)) for pattern in given)}
    return value


def _items(layout, voters, path, given):
    """Return the items of an unordered list (of item layout) that voters ((the list in a scene giving it, the scene's
    weight)) with more than half of the voters' weight contain, compared without their given leaves; an item with a
    blank leaf does not vote."""
    votes, first = {}, {}
    total = sum(weight for _, weight in voters)
    slot = _join(path, "0")
    for items, weight in voters:
        keys = set()
        for item in items:
            if _has_blank(item):
                continue
            value = plain(item)
            key = json.dumps(_without_given(layout, value, slot, given), sort_keys=True)
            keys.add(key)
            first.setdefault(key, value)
        for key in keys:
            votes[key] = votes.get(key, 0) + weight
    return [copy.deepcopy(first[key]) for key in sorted(votes) if 2 * votes[key] > total]


def _majority(layout, voters, path, given):
    """Return the leaf-wise weighted majority of voters ((a graded scene's value at path, of layout; the scene's
    weight)) as a plain value, with NO_CONSENSUS where no value wins."""
    voters = [(value, weight) for value, weight in voters if not _blank(value)]
    if layout.kind == "dict":
        voters = [(value, weight) for value, weight in voters if isinstance(value, dict)]
        if not voters:
            return NO_CONSENSUS
        return {name: _majority(field, [(value[name], weight) for value, weight in voters], _join(path, name), given)
                for name, field in layout.fields}
    if layout.kind == "list":
        voters = [(value, weight) for value, weight in voters if isinstance(value, list)]
        if not voters:
            return NO_CONSENSUS
        if layout.unordered:
            return _items(layout.item, voters, path, given)
        lengths = {len(value) for value, _ in voters}
        if len(lengths) != 1:
            raise ValueError(f"the translated scenes give {path} lists of different lengths {sorted(lengths)}")
        return [_majority(layout.item, [(value[index], weight) for value, weight in voters],
                          _join(path, str(index)), given) for index in range(lengths.pop())]
    votes = {}
    for value, weight in voters:
        key = json.dumps(value.value, sort_keys=True)
        votes[key] = votes.get(key, 0) + weight
    ranked = sorted(votes.items(), key=lambda vote: vote[1], reverse=True)
    if not ranked or (len(ranked) > 1 and ranked[1][1] == ranked[0][1]):
        return NO_CONSENSUS
    return json.loads(ranked[0][0])


def consensus(task, voters):
    """Return the leaf-wise weighted majority of voters ((the graded_form of a translation with its tags, its weight))
    in the grader's form, NO_CONSENSUS where no value wins (the whole scene when there is no voter). aboody1 eggs are
    numbered again from the entrance's node on, in their order."""
    value = _majority(GRADED_LAYOUTS[task], voters, "", GIVEN[task])
    if task == "aboody1" and isinstance(value, dict):
        for side in ("left", "right"):
            if isinstance(value[side], dict) and isinstance(value[side]["eggs"], list):
                for number, egg in enumerate(value[side]["eggs"], start=ENTRANCE_NODE + 1):
                    egg["node"] = number
    return value


def format_voters(scenes, left_out=None):
    """Return the voters of a consensus from scenes ({(format, reading): graded translation}), those of the format
    left_out left out: each format's readings share one vote, 1/n each (ADR 0001)."""
    sizes = Counter(name for name, _ in scenes)
    return [(scene, Fraction(1, sizes[name])) for (name, _), scene in scenes.items() if name != left_out]


def _absent_paths(value, path=""):
    """Yield the paths at which a reference scene has NO_CONSENSUS."""
    if _absent(value):
        yield path
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _absent_paths(item, _join(path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _absent_paths(item, _join(path, str(index)))


def is_cell(task, path):
    """Return whether the leaf at path of task's grader's form is a cell (a pair that NOT_CELLS does not exclude)."""
    field = _layout_at(GRADED_LAYOUTS[task], path)
    return (field is not None and field.kind == "pair"
            and not any(matches(pattern, path) for pattern in NOT_CELLS.get(task, ())))


def leaf_outcomes(task, reference, mine):
    """Compare mine (a graded translation with its tags) with reference (a graded scene, NO_CONSENSUS where it has no
    value) by translation_grader.compare. Return [path, outcome, tag, distance, part, cell] for every leaf compared
    (outcome as the grader's: correct, wrong, blank, missing or extra; part: scene_translation.group_of; cell:
    is_cell), leaving out the given leaves and every leaf the reference has no value for."""
    if _absent(reference):
        return []
    return [[path, outcome, tag, distance, group_of(task, path), is_cell(task, path)]
            for path, outcome, tag, distance in compare(task, reference, mine, list(_absent_paths(reference)))
            if outcome != "given"]


def _at(value, *keys):
    for key in keys:
        if not isinstance(value, (dict, list)):
            return NO_CONSENSUS
        value = value[key]
    return value


def key_pictures(task, whole, shown):
    """Return the key pictures of a trial of shown pictures from whole, the consensus of all its translated scenes:
    the pictures at which the agent's leaves differ from the previous picture's, or are blank there, and the last
    picture. Wu: the blue player, the boxes and the held box; baker1: the student's cell; aboody1 and aboody2 have one
    picture."""
    if task not in (*WU_TASKS, "baker1"):
        return list(range(shown))

    def state(t):
        if task == "baker1":
            parts = [_at(whole, "path", t)]
        else:
            parts = [_at(whole, "frames", t, "blue"), _at(whole, "frames", t, "boxes"),
                     _at(whole, "display", t, "held")]
        return None if any(_absent(part) for part in parts) else json.dumps(parts, sort_keys=True)

    states = [state(t) for t in range(shown)]
    keys = {t for t in range(1, shown) if states[t] is None or states[t - 1] is None or states[t] != states[t - 1]}
    return sorted(keys | {shown - 1})


def grid_span(task, trial):
    """Return the largest Manhattan distance between two cells of the trial's grid. The grid size is given in every
    translation request (the pictures' size, or the measured grid lines), so it is read from the true scene."""
    truth = true_scene(task, trial)
    if task in WU_TASKS:
        width, height = truth["grid"]["width"], truth["grid"]["height"]
    elif task == "baker1":
        width, height = truth["size"]
    elif task == "aboody1":
        width, height = FIELD_WIDTH, FIELD_HEIGHT
    else:
        width, height = truth["width"], truth["height"]
    return width + height - 2


def compare_trial(task, trial, row, failures, mode):
    """Compare every reading of one trial (row: its translations, as translations.json saves a trial) with the
    trial. Return the trial's record: its id, key pictures, grid span and, by format, each reading's record: its
    index in run_task; error (None, or why it has no translated scene); its numbers of blank and filled-in leaves;
    drawings (DRAWINGS: the touched pictures, undrawable and per picture the measures); and scenes, its leaf outcomes
    (leaf_outcomes) against the consensus of the other formats and against the true scene. Add an
    undrawable_translated_scene failure for every drawing that is undrawable."""
    reals = real_pictures(task, trial)
    names = list(row["readings"])
    scenes = {(name, k): graded_form(task, record["scene"], record["tags"]) for name in names
              for k, record in enumerate(row["readings"][name]) if record["scene"] is not None}
    references = {name: consensus(task, format_voters(scenes, left_out=name)) for name in names}
    truth = graded_form(task, true_scene(task, trial))
    found = {}
    for name in names:
        found[name] = []
        for k, record in enumerate(row["readings"][name]):
            index = row["indices"][name][k]
            if record["scene"] is None:
                found[name].append(dict(index=index, error="no translated scene: " + "; ".join(record["faults"])))
                continue
            scene = written(task, record["scene"])
            blanks = sorted(path for path, tag in record["tags"].items() if tag == "blank")
            filled_in = sorted(path for path, tag in record["tags"].items() if tag == "filled_in")
            cache = {}
            drawings = dict(as_written=_drawing(task, trial, scene, blanks, reals, True, cache),
                            stated_only=_drawing(task, trial, scene, blanks + filled_in, reals, False, cache))
            for kind, drawing in drawings.items():
                if drawing["undrawable"] is not None:
                    failures.append(dict(kind="undrawable_translated_scene", trial=row["id"], candidate=name,
                                         reading_index=index, mode=mode, drawing=kind, reason=drawing["undrawable"]))
            found[name].append(dict(index=index, error=None, blanks=len(blanks), filled_in=len(filled_in),
                                    drawings=drawings,
                                    scenes=dict(consensus=leaf_outcomes(task, references[name], scenes[name, k]),
                                                true_scene=leaf_outcomes(task, truth, scenes[name, k]))))
    whole = consensus(task, format_voters(scenes))
    return dict(id=row["id"], key_pictures=key_pictures(task, whole, len(trial["images"])),
                span=grid_span(task, trial), readings=found)


# Errors and weights.

def _kind(design):
    """Return the drawing (DRAWINGS) a picture design compares."""
    return "stated_only" if design.filled_in == "stated_only" else "as_written"


def _measure(design):
    return "tolerant" if design.strictness == "tolerant" else design.metric


def blank_costs(check, design):
    """Return, per format of a trial (compare_trial's record) and picture, what that picture costs a reading of the
    format whose treated (blank) leaf appears in it, when blanks count as wrong: max(worst(t), best(t) + floor),
    worst and best the largest and smallest errors under the picture design's measure among the format's readings
    drawn at that picture t. So a blank costs more than the best drawn reading there even where a true scene does not
    redraw exactly (aboody). Normalized within a format, the floor is the format's smallest positive excess
    e - best(t') of a drawn reading over the best at its picture t', at any picture of the trial; when the format's
    drawn readings show none, the trial's smallest positive excess (each measured within its own format at its
    picture), and 1 when there is none: the format's errors are then the mean of its best errors plus the floor times
    a share of blank pictures, so its weights within the format do not depend on the floor in any mapping. Normalized
    across the trial, the floor is the trial's smallest positive excess of a drawn reading over the trial's best
    drawn reading at its picture (every format's), on the scale of the differences between formats that row compares,
    and 1 when there is none. A picture none of the format's readings is drawn at is absent: it is left out for the
    format's readings."""
    measure = _measure(design)
    errors = {}
    for name, records in check["readings"].items():
        errors[name] = {}
        for record in records:
            if record["error"] is not None:
                continue
            for t, m in enumerate(record["drawings"][_kind(design)]["measures"]):
                if m is not None:
                    errors[name].setdefault(t, []).append(m[measure])
    if design.normalization == "across_trial":
        trial = {}
        for pictures in errors.values():
            for t, values in pictures.items():
                trial.setdefault(t, []).extend(values)
        floor = min((e - min(values) for values in trial.values() for e in values if e > min(values)), default=1.0)
        return {name: {t: max(max(values), min(values) + floor) for t, values in pictures.items()}
                for name, pictures in errors.items()}
    excess = {name: [e - min(values) for values in pictures.values() for e in values if e > min(values)]
              for name, pictures in errors.items()}
    floor = min((value for values in excess.values() for value in values), default=1.0)
    return {name: {t: max(max(values), min(values) + min(excess[name], default=floor))
                   for t, values in pictures.items()} for name, pictures in errors.items()}


def picture_error(record, design, keys, costs):
    """Return a compared reading's picture error under design and None, or None and why it has none. A picture a
    treated (blank) leaf appears in counts its cost for the reading's format (costs: blank_costs) when blanks count as
    wrong, and is left out when none of the format's readings is drawn there or blanks are left out."""
    drawing = record["drawings"][_kind(design)]
    if drawing["undrawable"] is not None:
        return None, "undrawable"
    used = keys if design.pictures == "key" else range(len(drawing["measures"]))
    values = []
    for t in used:
        if t not in drawing["touched"]:
            values.append(drawing["measures"][t][_measure(design)])
        elif design.blanks == "wrong" and t in costs:
            values.append(costs[t])
    return (mean(values), None) if values else (None, "nothing_compared")


def scene_error(record, design, span):
    """Return a compared reading's scene error under design and None, or None and why it has none."""
    scored = []
    for _, outcome, tag, distance, part, cell in record["scenes"][design.reference]:
        if design.filled_in == "stated_only" and tag == "filled_in" and outcome in ("correct", "wrong"):
            outcome = "blank"
        if outcome == "blank":
            if design.blanks == "left_out":
                continue
            matched, far = False, span
        elif outcome == "correct":
            matched, far = True, 0
        elif outcome == "wrong":
            far = span if distance is None else distance
            matched = (design.strictness == "tolerant" and cell and distance is not None
                       and distance <= TOLERANCE_CELLS)
        else:
            matched, far = False, span
        if design.metric == "cell_distance":
            if cell:
                scored.append((part, far))
        else:
            scored.append((part, 0.0 if matched else 1.0))
    if not scored:
        return None, "nothing_compared"
    if design.grouping == "per_part":
        parts = {}
        for part, value in scored:
            parts.setdefault(part, []).append(value)
        return mean(mean(values) for values in parts.values()), None
    return mean(value for _, value in scored), None


def row_errors(checks, design, names):
    """Return the errors of design (per format of names, trial and reading: a number or None) and why a reading has
    none (REASONS, or None), from compare_trial's records."""
    errors = {name: [] for name in names}
    reasons = {name: [] for name in names}
    for trial in checks:
        costs = blank_costs(trial, design) if design.compared == "pictures" else None
        for name in names:
            errors[name].append([])
            reasons[name].append([])
            for record in trial["readings"][name]:
                if record["error"] is not None:
                    error, reason = None, "no_translated_scene"
                elif design.compared == "pictures":
                    error, reason = picture_error(record, design, trial["key_pictures"], costs[name])
                else:
                    error, reason = scene_error(record, design, trial["span"])
                errors[name][-1].append(error)
                reasons[name][-1].append(reason)
    return errors, reasons


def usable_readings(models):
    """Return, per format, trial and reading, whether the main model has the reading's posterior."""
    return {name: [[r["posterior"] is not None for r in model[0]["readings"]] if model else [] for model in rows]
            for name, rows in models.items()}


def _rank(error, group):
    """Return the rank of error among the errors in group (the smallest 1), ties sharing their mean rank."""
    return 1 + sum(other < error for other in group) + (sum(other == error for other in group) - 1) / 2


def log_weights(errors, design, usable, reasons=None):
    """Return the log weight of every reading under design (per format, trial and reading; None for no weight) from
    its error: a weighable reading (an error and a posterior, usable) gets one from the weighable readings normalized
    together in its trial (its format's, or across the trial the trial's): exp from their smallest error and spread,
    rank among them, best only the smallest among them.

    A format none of whose readings with a posterior has an error in the trial is kept, so that an omission its
    readings share is not punished (ADR 0002): its readings with a posterior that have nothing compared (reasons, from
    row_errors) all get one log weight, 0 within a format (equal weights, the format's equal mass as in the main
    model) and across the trial the log of the mean, over the trial's other formats with a weighed reading, of their
    readings' mean weight (0 when there is none), so that its mass is the mean of theirs (across_trial). Its
    undrawable or untranslated readings stay out. Without reasons no format is kept."""
    names = list(errors)
    logs = {name: [[None] * len(trial) for trial in errors[name]] for name in names}
    for i in range(len(errors[names[0]]) if names else 0):
        weighable = [(name, k, error) for name in names for k, error in enumerate(errors[name][i])
                     if error is not None and usable[name][i][k]]
        groups = [weighable] if design.normalization == "across_trial" else \
            [[w for w in weighable if w[0] == name] for name in names]
        for group in groups:
            if not group:
                continue
            group_errors = [error for _, _, error in group]
            spread = pstdev(group_errors) if len(group_errors) > 1 else 0
            for name, k, error in group:
                if design.mapping == "exp":
                    logs[name][i][k] = 0.0 if spread == 0 else -(error - min(group_errors)) / (design.tau * spread)
                elif design.mapping == "rank":
                    logs[name][i][k] = math.log(len(group) + 1 - _rank(error, group_errors))
                elif error == min(group_errors):
                    logs[name][i][k] = 0.0
        if reasons is None:
            continue
        compared = {name for name, _, _ in weighable}
        kept = {name: [k for k, reason in enumerate(reasons[name][i]) if reason == "nothing_compared"
                       and usable[name][i][k]] for name in names if name not in compared}
        means = [mean(math.exp(log) for log in logs[name][i] if log is not None) for name in names
                 if any(log is not None for log in logs[name][i])]
        shared = math.log(mean(means)) if design.normalization == "across_trial" and means else 0.0
        for name, ks in kept.items():
            for k in ks:
                logs[name][i][k] = shared
    return logs


def row_counts(errors, reasons, logs, usable):
    """Return a row's counts: its readings, those it weighs and those it does not, by reason (REASONS); and how many
    (trial, format) pairs log_weights kept with nothing compared (kept_formats) and their readings it weighs equally
    (kept_readings, among the weighed)."""
    counts = dict(readings=0, weighed=0, **dict.fromkeys(REASONS, 0), kept_formats=0, kept_readings=0)
    for name in errors:
        for i, trial in enumerate(errors[name]):
            kept = [k for k, error in enumerate(trial) if error is None and logs[name][i][k] is not None]
            counts["kept_formats"] += bool(kept)
            counts["kept_readings"] += len(kept)
            for k, error in enumerate(trial):
                counts["readings"] += 1
                if logs[name][i][k] is not None:
                    counts["weighed"] += 1
                elif error is None:
                    counts[reasons[name][i][k]] += 1
                elif not usable[name][i][k]:
                    counts["no_posterior"] += 1
                else:
                    counts["not_best"] += 1
    return counts


def across_trial(main, logs, failures, row):
    """Return the row with the reading weights (logs) normalized across the trial, and each reading's weight: each
    format's mass proportional to the mean weight of its weighed readings (a log weight and a posterior), renormalized
    over the formats, and shared among its readings in proportion to their weights. So the trial's readings are mixed
    as one format (reweighting.reweighted) with each log weight lowered by the log of its format's number of weighed
    readings, then components 7-8 as in the main model (saved.bayesian_rows)."""
    names = list(main.models)
    merged, merged_logs, sizes = [], [], []
    for i in range(len(main.ids)):
        records, weights, size = [], [], {}
        for name in names:
            model = main.models[name][i]
            found = model[0]["readings"] if model else []
            kept = [log is not None and r["posterior"] is not None for r, log in zip(found, logs[name][i], strict=True)]
            records.extend(found)
            weights.extend(log - math.log(sum(kept)) if keep else None for log, keep in zip(logs[name][i], kept))
            size[name] = None if model is None else len(found)
        merged.append([dict(readings=records, posterior=None, marginal_likelihood=None)] if records else None)
        merged_logs.append(weights)
        sizes.append(size)
    models = reweighted({ALL_READINGS: merged}, {ALL_READINGS: merged_logs})
    answers = bayesian_rows(main, models, main.states, failures, row)
    flat = mixture_weights(models, {ALL_READINGS: merged_logs})[ALL_READINGS]
    weights = {name: [] for name in names}
    for i, size in enumerate(sizes):
        start = 0
        for name in names:
            if size[name] is None:
                weights[name].append(None)
                continue
            weights[name].append((flat[i] or [])[start:start + size[name]])
            start += size[name]
    return answers, weights


def weighted(main, weightings, designs, failures):
    """Return the row of every weighting ({row: one answer dict or None per trial}) and each reading's weight in it:
    within a format as reading_weights.weighted_rows does, across the trial with across_trial."""
    within = {row: logs for row, logs in weightings.items() if designs[row].normalization == "within_format"}
    rows, weights = weighted_rows(main, within, failures)
    for row, logs in weightings.items():
        if row not in within:
            rows[row], weights[row] = across_trial(main, logs, failures, row)
    return {row: rows[row] for row in weightings}, {row: weights[row] for row in weightings}


# Inputs and the ablation.

def _command(task, pilot):
    """Return the command that translates task's readings in both modes: run_scene_translation replaces
    translations.json with the modes it is given, so asking for one would remove the other's."""
    return (f"uv run --no-sync python -m vlmbtom.commands.run_scene_translation {task} --modes {' '.join(MODES)}"
            + ("" if pilot is None else f" --pilot {pilot}"))


def translations(main, mode, pilot=None):
    """Return the saved translations of mode for the main model's trials (translations.json in <task>/ablations_0_3/
    scene_translation/), or with pilot those of its first pilot trials from the pilot's file (pilot/translations.json).
    Raise FileNotFoundError or ValueError, naming the command that makes them, when they are missing or of other
    trials."""
    folder = main.folder / report.OUTPUT / STAGE
    path = folder / "translations.json" if pilot is None else folder / "pilot" / "translations.json"
    command = _command(main.task, pilot)
    if not path.is_file():
        raise FileNotFoundError(f"No scene translations in {path}: run {command} first.")
    saved = json.loads(path.read_text())
    if mode not in saved["translations"]:
        raise ValueError(f"{path} has no {mode} translations: run {command} first.")
    wanted = main.ids if pilot is None else main.ids[:pilot]
    whole = saved["pilot"] is None and saved["ids"] == wanted
    if saved["ids"][:len(wanted)] != wanted or (pilot is None and not whole):
        raise ValueError(f"{path} does not translate the {'' if pilot is None else f'first {pilot} '}trials of the "
                         f"main model of {main.task}: run {command}.")
    return saved["translations"][mode][:len(wanted)]


def check_readings(main, given, chosen, mode, pilot=None):
    """Raise ValueError unless given (translations of the trials at the indices chosen) translates exactly the
    readings the main model judged, by format, in its order: the same run_task indices, and each record's text_sha256
    the text_hash of the reading's text (saved.readings)."""
    judged = readings(main)
    command = _command(main.task, pilot)
    for i, row in zip(chosen, given, strict=True):
        for name in sorted(set(main.models) | set(row["readings"])):
            expected = judged.indices[name][i] if name in judged.indices else []
            found = row["indices"].get(name) if name in row["readings"] else None
            if found != expected or len(row["readings"].get(name, [])) != len(expected):
                raise ValueError(f"The {mode} translations of {main.task} trial {row['id']} ({name}) are of run_task "
                                 f"readings {found}, but the main model judged {expected}: translate the main model's "
                                 f"run_task run again ({command}).")
            texts = judged.texts[name][i] if name in judged.texts else []
            for k, (record, text) in enumerate(zip(row["readings"].get(name, []), texts, strict=True)):
                if "text_sha256" not in record or record["text_sha256"] != text_hash(text):
                    problem = ("saves no text_sha256" if "text_sha256" not in record else
                               "is of another text than the reading the main model judged")
                    raise ValueError(f"The {mode} translation of {main.task} trial {row['id']} ({name}, run_task "
                                     f"reading {expected[k]}) {problem}: translate the main model's run_task run "
                                     f"again ({command}).")


def inputs(main, ablation, indices=None):
    """Return the saved translations of the render-and-compare ablation's mode (ABLATIONS) for the trials at indices
    (every trial when None, else the first trials of the scene translation pilot), checked against the main model's
    readings (translations, check_readings). Sends no request; run_ablations_0_3 calls it before any check does."""
    mode = ablation.removeprefix(f"{CHECK}_")
    chosen = list(range(len(main.ids))) if indices is None else list(indices)
    pilot = None if indices is None else len(chosen)
    given = translations(main, mode, pilot)
    check_readings(main, given, chosen, mode, pilot)
    return given


def ablation(name):
    """Return the computation of the render-and-compare ablation name (ABLATIONS): (main, failures, client, indices)
    -> (rows or None for a pilot, outputs, log weightings). Outputs: checks (compare_trial's records), errors (per
    row), counts (per row) and, for a full run, reading_weights (per row). No requests; client is not used."""
    mode = name.removeprefix(f"{CHECK}_")
    designs = {f"{name}_{design}": DESIGNS[design] for design in DESIGNS}

    def compute(main, failures, client=None, indices=None):
        chosen = list(range(len(main.ids))) if indices is None else list(indices)
        given = inputs(main, name, indices)
        checks = [compare_trial(main.task, main.data["trials"][i], row, failures, mode)
                  for i, row in zip(chosen, given, strict=True)]
        names = list(main.models)
        usable = {key: [value[i] for i in chosen] for key, value in usable_readings(main.models).items()}
        errors, counts, weightings = {}, {}, {}
        for row, design in designs.items():
            errors[row], reasons = row_errors(checks, design, names)
            weightings[row] = log_weights(errors[row], design, usable, reasons)
            counts[row] = row_counts(errors[row], reasons, weightings[row], usable)
        outputs = dict(checks=checks, errors=errors, counts=counts)
        if indices is not None:
            return None, outputs, {}
        rows, weights = weighted(main, weightings, designs, failures)
        return rows, dict(outputs, reading_weights=weights), weightings

    return compute
