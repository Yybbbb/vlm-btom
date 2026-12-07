"""Hand-filled readings (ADR 0004): a trial's VLM-designed formats filled in by hand from the trial's ground truth, to
measure how much of the main model's error comes from misreads (component 1) and how many errors scene translation adds.

The case study uses only the batch BATCH: its proposals and readings (run <BATCH>-<task>-readings) and its main-model
inference (run <BATCH>-<task>-inference) in outputs/models/<model>[-thinking]/<task>/; load_batch checks both run names.

Step 1. select draws TRIALS_PER_TASK trials per task, with the fixed seed SEED, from the trials the main model scored (a
main row and at least one finite human mean): one generator, the tasks in TASKS order, each task's pool in data order
permuted once; the first TRIALS_PER_TASK of each permutation are selected, so a smaller selection is a prefix of a
larger one. export writes, per selected trial and format the trial has, one template file: the format, the reading
request the reader was sent (comparison.reading_request) with its template, the VLM's reading 0 for reference, the
trial's truth (drawing.true_scene, the task loader's truth and the stimulus geometry measured or drawn by the code that
reads or draws the pictures) and an empty "fill".

Step 2. import_task turns each filled template into a reading as comparison.series makes a VLM reading (validate, then
render), and lists what the check rejects. infer runs the main model's component 6 on them (one reading per format, at
the positions of the main model's reading 0, in the run truth_run(task)); components 7-8 and the comparison with the
batch's VLM readings on the same trials are compare's (no requests). translate runs scene translation (one_request)
on them in the run TRANSLATION_RUN and grades each translation against the true scene. Everything is written under
outputs/models/<model>[-thinking]/truth_case/<task>/.
"""
import hashlib
import json
from collections import Counter
from math import dist
from pathlib import Path

import numpy as np
from PIL import Image

from vlmbtom.ablations_0_3 import scene_translation
from vlmbtom.ablations_0_3 import translation_grader as grader
from vlmbtom.ablations_0_3.drawing import TASKS, true_scene
from vlmbtom.ablations_0_3.scene_translation import Inputs, saved_inputs, translate_trials
from vlmbtom.ablations_0_3.translation_grader import OUTCOMES, TAG_OUTCOMES, grade
from vlmbtom.ablations_4_7 import saved
from vlmbtom.commands import start_run
from vlmbtom.commands.infer_mental_states import (CANDIDATE_ORDER, LIKELIHOODS, MAIN_LIKELIHOOD, MIXED,
                                                  REFERENCE_GAMMA, ROW, format_models, output_name, predict,
                                                  task_states_file)
from vlmbtom.commands.run_task import TASKS as TASK_CONFIGS, instruction_header
from vlmbtom.config import ROOT
from vlmbtom.evaluation.scoring import headline_scopes, participant_targets, scope_tags, score, summarize
from vlmbtom.inference import rating_scale
from vlmbtom.readouts import bayesian, forced_choice, mental_states
from vlmbtom.readouts.inputs import stimulus
from vlmbtom.representation.format_choice.comparison import observed, reading_request, render, validate
from vlmbtom.representation.format_choice.proposer import CANDIDATES
from vlmbtom.results import run_folder, save, save_text
from vlmbtom.scene_reading.aboody1.grid import locate
from vlmbtom.scene_reading.aboody1.scene import SIDES
from vlmbtom.scene_reading.aboody2.grid import boundaries
from vlmbtom.scene_reading.aboody2.scene import quantities
from vlmbtom.scene_reading.wu import render as wu_render
from vlmbtom.tasks import baker_pictures
from vlmbtom.tasks.baker import CUISINES

BATCH = "c03-main-2026-12-06b"
SEED = 0
TRIALS_PER_TASK = 6
# The case study's folder beside the tasks' folders: outputs/models/<model>[-thinking]/truth_case/.
OUTPUT = "truth_case"
SELECTION = "selection.json"


def readings_run(task):
    return f"{BATCH}-{task}-readings"


def inference_run(task):
    return f"{BATCH}-{task}-inference"


def output_folder():
    """Return the case study's folder, beside the tasks' run folders (it follows VLM_THINKING as run_folder does)."""
    return run_folder(TASKS[0]).parent / OUTPUT


def load_batch(task):
    """Return task's run folder after checking that its readings and its main-model inference are the batch's runs.

    Raise ValueError naming the run found otherwise."""
    folder = run_folder(task)
    for path, expected in ((folder / "run.json", readings_run(task)),
                           (folder / output_name(MAIN_LIKELIHOOD) / "run.json", inference_run(task))):
        found = json.loads(path.read_text())["run"]
        if found != expected:
            raise ValueError(f"{path} is run {found}, not the batch's run {expected}")
    return folder


def scored_trials(task, folder):
    """Return the IDs of the trials of task the main model scored, in data order: those with a main-model row in the
    batch's inference and at least one finite human mean."""
    config = TASK_CONFIGS[task]
    data = config.loader.load(task)
    _, means = participant_targets(data, config.loader.human(task))
    saved = json.loads((folder / output_name(MAIN_LIKELIHOOD) / "ratings.json").read_text())
    ids = [trial["id"] for trial in data["trials"]]
    if saved["ids"] != ids:
        raise ValueError(f"the batch's inference of {task} is not over the task's trials in data order")
    rows = saved["ratings"][saved["main"]]
    return [t for t, row, mean in zip(ids, rows, means, strict=True) if row is not None and np.isfinite(mean).any()]


def _formats(folder):
    """Return the batch's formats by trial and its readings by format and trial."""
    proposals = json.loads((folder / "representation/format_choice.json").read_text())
    candidates = {row["id"]: row["candidates"] for row in proposals["trials"]}
    readings = {name: {row["id"]: row["readings"]
                       for row in json.loads((folder / f"representation/format_choice/{name}.json").read_text())}
                for name in CANDIDATES}
    return candidates, readings


def select(count=TRIALS_PER_TASK, seed=SEED):
    """Draw count trials per task (see the module docstring) and return the selection record."""
    generator = np.random.default_rng(seed)
    tasks = {}
    for task in TASKS:
        folder = load_batch(task)
        pool = scored_trials(task, folder)
        if len(pool) < count:
            raise ValueError(f"{task} has {len(pool)} scored trials, fewer than {count}")
        order = generator.permutation(len(pool))
        drawn = [pool[k] for k in order[:count]]
        candidates, readings = _formats(folder)
        notes = {}
        for trial in drawn:
            missing = [name for name in CANDIDATES if name not in candidates[trial]]
            unread = [name for name in CANDIDATES if name in candidates[trial]
                      and all(sample["record"] is None for sample in readings[name][trial])]
            if missing or unread:
                notes[str(trial)] = dict(formats_without_proposal=missing, formats_without_valid_reading=unread)
        tasks[task] = dict(readings_run=readings_run(task), inference_run=inference_run(task), pool_size=len(pool),
                           drawn=drawn, notes=notes)
    return dict(batch=BATCH, seed=seed, trials_per_task=count,
                rule="numpy default_rng(seed); for each task in order " + ", ".join(TASKS) + ", permute its scored "
                     "trials (data order) once and take the first trials_per_task; a smaller selection is a prefix",
                tasks=tasks)


# Stimulus truth by task: what the truth data says, placed on the pictures by the code that draws or reads them.

def _picture(path):
    with Image.open(ROOT / path) as image:
        return image.convert("RGB")


def _wu(task, trial):
    """Wu frames, as scene_reading/wu/render.py draws them (game.py's geometry)."""
    truth = trial["truth"]
    width, height = truth["grid"]["width"], truth["grid"]["height"]
    cell_pixels, margin = wu_render.CELL, wu_render.MARGIN

    def cell(c):
        return dict(cell=list(c), pixel_left_top=list(wu_render._top_left(c)), pixel_centre=list(wu_render._center(c)))

    def boundary_pixel(point):
        return [cell_pixels * point[0] + margin, cell_pixels * point[1] + margin]

    walls = []
    for a, b in truth["walls"]:
        if a[1] == b[1]:
            x, y = max(a[0], b[0]), a[1]
            ends = [[x, y], [x, y + 1]]
        else:
            x, y = a[0], max(a[1], b[1])
            ends = [[x, y], [x + 1, y]]
        walls.append(dict(between_cells=[a, b], boundary_segment=ends, pixel_segment=[boundary_pixel(p) for p in ends]))
    frames = []
    for i, (frame, display) in enumerate(zip(truth["frames"], truth["display"], strict=True)):
        held = {tuple(c) for c in display["held"]}
        boxes = [dict(box=k, held_by_blue=tuple(track[i]) in held, **cell(track[i]))
                 for k, track in enumerate(truth["box_tracks"])]
        # The panel lines top to bottom, as render._frame writes them.
        panel = ["time left:", str(display["time_left"])]
        if task == "wu2" and display["result"] is None:
            panel.append(f"{'red' if i % 2 == 0 else 'blue'}'s turn")
        panel.append("result:")
        if display["result"]:
            panel.append(display["result"].upper())
        frames.append(dict(frame=i, red=cell(frame["red"]), blue=cell(frame["blue"]), boxes=boxes, panel_text=panel))
    grid_width = cell_pixels * width + wu_render.WALL_WIDTH
    return dict(
        geometry=(f"Cell (column c, row r), c from 0 (left) to {width - 1}, r from 0 (top) to {height - 1}, covers "
                  f"pixels x {cell_pixels}c+{margin} to {cell_pixels}c+{cell_pixels + margin - 1} and y "
                  f"{cell_pixels}r+{margin} to {cell_pixels}r+{cell_pixels + margin - 1} (centre "
                  f"{cell_pixels}c+{cell_pixels // 2 + margin}, {cell_pixels}r+{cell_pixels // 2 + margin}). Grid "
                  f"boundary point (X, Y), X 0 to {width}, Y 0 to {height}, is pixel ({cell_pixels}X+{margin}, "
                  f"{cell_pixels}Y+{margin}). The grid spans pixels x 0 to {grid_width - 1}; the side panel x "
                  f"{grid_width} to {grid_width + wu_render.SIDEBAR_WIDTH - 1}. Outer walls run along the top (Y = 0), "
                  f"the right (X = {width}) and the bottom (Y = {height}) of the grid; the left edge has none. A held "
                  "box has a blue outline and a blue handle to the blue player."),
        grid=dict(width=width, height=height),
        star=cell(truth["goal"]),
        inner_walls=walls,
        frames=frames)


def _baker(trial):
    """baker1 steps and question picture, as tasks/baker_pictures.py draws them."""
    truth = trial["truth"]
    if [t["cuisine"] for t in truth["trucks"]] != list(CUISINES):
        raise ValueError(f"baker1 trial {trial['id']} does not list the trucks in the drawn order {CUISINES}")
    width, height = truth["size"]
    scale = baker_pictures.SCALE
    map_height = (height + 1) * scale
    buildings = [tuple(b["origin"] + b["size"]) for b in truth["buildings"]]
    spots = truth["parking_spots"]
    path = truth["path"]
    last = len(path) - 1
    truck_cells = [t["cell"] for t in truth["trucks"]]

    def cell(c):
        return None if c is None else dict(cell=list(c), pixel_centre=[c[0] * scale, map_height - c[1] * scale])

    def hidden(observer, c):
        # As representation/truth_reading.py: the line of sight to the cell's centre touches a building.
        return bool(baker_pictures.occluded(tuple(observer), c[0], c[1], buildings))

    def view(observer, trucks):
        return dict(unshaded_parking_spots=[s for s in spots if not hidden(observer, s)],
                    trucks_shaded=[t["cuisine"] for t in trucks if t["cell"] and hidden(observer, t["cell"])])

    steps = []
    for i, c in enumerate(path):
        steps.append(dict(frame=i, student=cell(c), path_drawn=path[:i + 1],
                          student_eating=i == last and c in truck_cells,
                          panel_text="Pause" if i == last else "Play: click to see next step",
                          **view(c, truth["trucks"])))
    # The question picture (baker_pictures.truck_question): the student at his first cell, only the first truck
    # drawn, a red "?" on the second parking spot, no path and an empty panel.
    first = truth["trucks"][0]
    question = dict(student=cell(path[0]), trucks_drawn=[dict(letter="K", cuisine=first["cuisine"],
                                                              **cell(first["cell"]))],
                    question_mark=cell(spots[1]), student_eating=path[0] in (first["cell"], spots[1]),
                    panel_text="", **view(path[0], [first]))
    half = scale // 2
    return dict(
        geometry=(f"Cell (x, y), x from 1 (left) to {width}, y from 1 (bottom) to {height}, has its centre at pixel "
                  f"({scale}x, {map_height}-{scale}y) and spans {half} pixels to each side. The campus (white) spans "
                  f"pixels x {half} to {width * scale + half} and y {half} to {height * scale + half}; the map is "
                  f"{(width + 1) * scale} x {map_height} pixels with a {baker_pictures.PANEL_HEIGHT}-pixel text panel "
                  "below it. A building with origin (x0, y0) and size (w, h) covers columns x0 to x0+w-1 and rows y0 "
                  "to y0+h-1. Shading is judged at a cell's centre, as representation/truth_reading.py does."),
        buildings=[dict(origin=b["origin"], size=b["size"],
                        cells=[b["origin"], [b["origin"][0] + b["size"][0] - 1, b["origin"][1] + b["size"][1] - 1]])
                   for b in truth["buildings"]],
        parking_spots=[cell(s) for s in spots],
        trucks=[dict(cuisine=t["cuisine"], letter=t["cuisine"][0], position=cell(t["cell"])) for t in truth["trucks"]],
        steps=steps,
        question_picture=question)


def _aboody1(trial):
    """The egg picture: its two fields' grid lines measured by scene_reading/aboody1/grid.py, the eggs drawn on grid
    crossings as scene_reading/aboody1/render.py draws them."""
    truth = trial["truth"]
    axes = locate(_picture(trial["images"][0]))
    fields = {}
    for side in SIDES:
        xs, ys = axes[side]
        field = truth[side]
        node, x, y = field["entrance"]
        fields[side] = dict(
            grid_lines_x=xs, grid_lines_y=ys, pixel_box=[min(xs), min(ys), max(xs), max(ys)],
            entrance=dict(node=node, grid=[x, y], pixel=[xs[x], ys[y]]),
            eggs=[dict(node=n, grid=[ex, ey], pixel_centre=[xs[ex], ys[ey]], prize=n == field["prize_node"])
                  for n, ex, ey in field["eggs"]])
    return dict(
        geometry=("Each field has 25 vertical and 19 horizontal grid lines. Grid node (x, y): x counts vertical lines "
                  "from the field's inner edge (the edge nearer the picture's centre, x = 0) outward, y counts "
                  "horizontal lines from the bottom edge (y = 0) upward; node (x, y) is pixel (grid_lines_x[x], "
                  "grid_lines_y[y]). Eggs sit on grid crossings; the prize egg has a white ring. The entrance node "
                  "(0, 0) is the field's bottom inner corner, beside its door. The arrow from the person goes to the "
                  "door of the chosen field. The truth is oriented as the picture is (osf_scene_mirrored records "
                  "whether the source listed the fields the other way round)."),
        chosen_field=truth["choice"], osf_scene_mirrored=trial.get("osf_scene_mirrored"), fields=fields)


def _aboody2(trial):
    """The pirate picture: its sea grid measured by scene_reading/aboody2/grid.py."""
    scene = trial["truth"]["picture"]
    xs, ys = boundaries(_picture(trial["images"][0]))
    if (scene["width"], scene["height"]) != (len(xs) - 1, len(ys) - 1):
        raise ValueError(f"aboody2 trial {trial['id']}: the truth's grid is not the picture's")

    def cell(c):
        x, y = c
        return dict(cell=list(c), pixel_box=[xs[x], ys[y], xs[x + 1], ys[y + 1]],
                    pixel_centre=[(xs[x] + xs[x + 1]) / 2, (ys[y] + ys[y + 1]) / 2])

    land, direct, via_map, _ = quantities(dict(island=[*scene["land"], scene["beach"]], ship=scene["ship"],
                                                beach=scene["beach"], map=scene["map"], via_map=scene["fetched_map"]))
    return dict(
        geometry=(f"Cell (x, y), x from 0 (left) to {scene['width'] - 1}, y from 0 (top) to {scene['height'] - 1}, "
                  "spans pixels grid_lines_x[x] to grid_lines_x[x+1] and grid_lines_y[y] to grid_lines_y[y+1]. In the "
                  "picture (scene_reading/aboody2/palette.py colours) land cells are brown, the beach is the pale "
                  "cell of the island, the ship is the orange-yellow star-shaped icon and the map is the green "
                  "square. fetched_map: the dashed route goes to the map (true) or not (false)."),
        grid_lines_x=xs, grid_lines_y=ys,
        ship=cell(scene["ship"]), beach=cell(scene["beach"]), map=cell(scene["map"]),
        land_cells_without_beach=land, island_cells_with_beach=land + 1, fetched_map=scene["fetched_map"],
        distances_in_cells=dict(ship_to_beach=direct, ship_to_map_to_beach=via_map,
                                ship_to_map=dist(scene["ship"], scene["map"]),
                                map_to_beach=dist(scene["map"], scene["beach"])))


def stimulus_truth(task, trial):
    """Return the stimulus truth of trial in task (see the per-task functions above)."""
    if task in ("wu1", "wu2"):
        return _wu(task, trial)
    if task == "baker1":
        return _baker(trial)
    if task == "aboody1":
        return _aboody1(trial)
    if task == "aboody2":
        return _aboody2(trial)
    raise ValueError(f"no stimulus truth for task {task!r}")


def _pictures(trial, shown):
    labelled = [(part.label, part.path) for part in shown.parts]
    result = []
    for label, path in labelled:
        with Image.open(ROOT / path) as image:
            result.append(dict(label=label, path=str(ROOT / path), size=list(image.size)))
    return result


def templates(task, trial_ids):
    """Yield (trial ID, format, template) for every format each of trial_ids has in the batch."""
    folder = load_batch(task)
    config = TASK_CONFIGS[task]
    trials = {trial["id"]: trial for trial in config.loader.load(task)["trials"]}
    candidates, readings = _formats(folder)
    for trial_id in trial_ids:
        trial = trials[trial_id]
        shown = stimulus(trial, config.representation)
        truth = dict(true_scene=true_scene(task, trial), task_truth=trial["truth"],
                     stimulus=stimulus_truth(task, trial))
        pictures = _pictures(trial, shown)
        for name in CANDIDATES:
            candidate = candidates[trial_id].get(name)
            if candidate is None:
                continue
            text = reading_request(candidate, shown.frame_count, shown.caption, bool(shown.question_parts))
            samples = readings[name][trial_id]
            vlm = dict(reading=0, text=samples[0]["text"] if samples[0]["record"] is not None else None)
            if samples[0]["record"] is None:
                vlm["dropped"] = True
                valid = [r for r, s in enumerate(samples) if s["record"] is not None]
                if valid:
                    vlm["first_valid_reading"] = dict(reading=valid[0], text=samples[valid[0]]["text"])
            yield trial_id, name, dict(
                task=task, trial=trial_id, format=name,
                batch=dict(readings_run=readings_run(task), inference_run=inference_run(task),
                           proposals=str((folder / "representation/format_choice.json").relative_to(ROOT)),
                           readings=str((folder / f"representation/format_choice/{name}.json").relative_to(ROOT))),
                pictures=pictures,
                format_proposal=candidate,
                reading_request=dict(displayed_pictures=shown.frame_count,
                                     question_picture_shown=bool(shown.question_parts), text=text,
                                     # The request's last line is the template, as reading_request writes it.
                                     template=json.loads(text.rsplit("\n", 1)[1])),
                vlm_reading=vlm,
                truth=truth,
                fill=None,
                null_reasons={},
                # Entry -> how a value was measured in a picture file, or how an ambiguous definition was read.
                notes={})


def template_path(folder, task, trial, name):
    return folder / task / str(trial) / f"{name}.json"


def export(folder, selection):
    """Write the templates of selection under folder; return the number written per task. A template file whose fill
    is not null is never replaced (ValueError)."""
    counts = {}
    for task, chosen in selection["tasks"].items():
        counts[task] = 0
        for trial, name, template in templates(task, chosen["drawn"]):
            path = template_path(folder, task, trial, name)
            if path.is_file() and json.loads(path.read_text()).get("fill") is not None:
                raise ValueError(f"{path} is already filled; it is not replaced")
            save(path, template)
            counts[task] += 1
    return counts


# ---- Step 2: import the filled templates, run components 4-8 on them, compare with the batch, translate them. ----

# One hand-filled reading per format and trial. Components 6 and scene translation ask about it at the main model's
# positions of reading 0 (its index in the positions), in the case study's own runs.
READING_INDEX = 0
TRANSLATION_MODE = "one_request"
RUN_DATE = "2026-12-06"
TRANSLATION_RUN = f"c03-truth-case-translation-{RUN_DATE}"
TRUTH, VLM = "truth", "vlm"
MATCHED = "matched_formats_mixed"


def truth_run(task):
    """Return the run name of the case study's components 4-8 on task."""
    return f"c03-truth-case-{RUN_DATE}-{task}"


def case_folder(task):
    """Return the case study's folder of task: readings.json, inference/, comparison/ and translation/."""
    return output_folder() / task


def null_reason_notes(notes, reasons):
    """Return a missing_null_reason note for each reported null (validate's notes) without a reason in reasons (keyed
    by entry name, or name[i] for item i), and an unused_null_reason note for each reason given for no reported null."""
    result, nulls = [], set()
    for note in notes:
        if note["kind"] == "undetermined_value" and note["reason"] == "reported_null":
            key = note["entry"] + (f"[{note['item']}]" if "item" in note else "")
            nulls.add(key)
            if key not in reasons and note["entry"] not in reasons:
                result.append(dict(kind="missing_null_reason", entry=key))
    for key in reasons:
        if key not in nulls and not any(n.startswith(key + "[") for n in nulls):
            result.append(dict(kind="unused_null_reason", entry=key))
    return result


def import_template(path, candidate, count, stimulus_word):
    """Return one filled template (path) as a reading of its format (candidate) for count displayed pictures, as
    comparison.series makes a VLM reading: the fill validated by comparison.validate (a bad item becomes undetermined)
    and rendered by comparison.render; None for a template not filled yet.

    The reading is dict(record, text, rejected, diagnostics, null_reason_notes, null_reasons, notes, fill_sha256).
    rejected lists what series would send back to the VLM as a fault: an extra key, a value undetermined for another
    reason than a reported null, every value undetermined, or a fill that is not a JSON object (record and text None).
    Raise ValueError when the template's format is not candidate (the batch's)."""
    template = json.loads(path.read_text())
    if template["fill"] is None:
        return None
    if template["format_proposal"] != candidate:
        raise ValueError(f"{path}: its format is not the batch's format")
    reasons = template.get("null_reasons") or {}
    common = dict(null_reasons=reasons, notes=template.get("notes") or {},
                  fill_sha256=hashlib.sha256(json.dumps(template["fill"], sort_keys=True).encode()).hexdigest())
    notes = []
    try:
        record = validate(template["fill"], candidate, count, notes)
    except ValueError as error:
        return dict(record=None, text=None, rejected=[dict(kind="invalid_fill", reason=str(error))], diagnostics=notes,
                    null_reason_notes=[], **common)
    rejected = [n for n in notes if n["kind"] == "extra_key"
                or n["kind"] == "undetermined_value" and n["reason"] != "reported_null"]
    if not any(map(observed, record.values())):
        rejected.append(dict(kind="no_observed_value", reason="every read value is undetermined"))
    return dict(record=record, text=render(record, candidate, stimulus_word), rejected=rejected, diagnostics=notes,
                null_reason_notes=null_reason_notes(notes, reasons), **common)


def import_task(folder, task, trial_ids):
    """Import the templates of trial_ids in task from folder (template_path). Return one row per trial: its id and,
    for every format the trial has in the batch, its reading (import_template; None when not filled yet). Raise
    FileNotFoundError for a missing template."""
    batch = load_batch(task)
    config = TASK_CONFIGS[task]
    trials = {trial["id"]: trial for trial in config.loader.load(task)["trials"]}
    candidates, _ = _formats(batch)
    rows = []
    for trial in trial_ids:
        count = stimulus(trials[trial], config.representation).frame_count
        readings = {}
        for name in CANDIDATES:
            if name not in candidates[trial]:
                continue
            path = template_path(folder, task, trial, name)
            if not path.is_file():
                raise FileNotFoundError(f"missing template {path}")
            reading = import_template(path, candidates[trial][name], count, config.representation.STIMULUS)
            readings[name] = reading if reading is None else dict(reading, template=str(path))
        rows.append(dict(id=trial, readings=readings))
    return rows


def selected(task):
    """Return the selection's trials of task, from selection.json."""
    return json.loads((output_folder() / SELECTION).read_text())["tasks"][task]["drawn"]


def require_complete(task, rows):
    """Raise ValueError naming every template of rows (import_task) not filled yet or rejected by the check."""
    unfilled = [f"{row['id']}/{name}" for row in rows for name, r in row["readings"].items() if r is None]
    rejected = {f"{row['id']}/{name}": r["rejected"] for row in rows for name, r in row["readings"].items()
                if r is not None and r["rejected"]}
    if unfilled or rejected:
        raise ValueError(f"{task}: templates not filled {unfilled}; rejected by the check {json.dumps(rejected)}")


def _reading_inputs(rows, names):
    """Return per trial the reading texts and their indices by format: one hand-filled reading, index READING_INDEX."""
    texts = [{name: [row["readings"][name]["text"]] if row["readings"].get(name) else [] for name in names}
             for row in rows]
    indices = [{name: [READING_INDEX] if row["readings"].get(name) else [] for name in names} for row in rows]
    return texts, indices


def infer(task, client, rows, out):
    """Run components 6 of the main model on the hand-filled readings of rows (import_task, every one filled and
    accepted) in task, as the main model ran it, and save the models under out (likelihoods.json, diagnostics.json and
    run.json). Return the models: format -> one model list per trial of rows (None without a reading).

    As the main model: the instruction headers and agent of the batch's inference (ablations_4_7.saved, which first
    checks that components 7-8 reproduce the saved main row); the task's archive of components 4-5 and the state
    scores (task_states.json, which must be the states the batch's inference saved; never built here); the main
    likelihood (MAIN_LIKELIHOOD) at its positions (task, likelihood, trial, format, reading, stage and attempt), its
    seeds and the client's thinking budget. Each format's one reading has weight 1 (equal weights over one reading).
    client must be the run truth_run(task) with the thinking switch on, as the batch; ValueError otherwise."""
    require_complete(task, rows)
    if client.run != truth_run(task):
        raise ValueError(f"the case study's run of {task} is {truth_run(task)}, not {client.run}")
    if not client.settings.thinking:
        raise ValueError("the batch's main model ran with the thinking switch on (VLM_THINKING=1)")
    main = saved.load(task)
    if main.folder != load_batch(task) or run_folder(task, client.model_id) != main.folder:
        raise ValueError(f"the client's model folder is not the batch's {main.folder}")
    source = saved.readings(main)
    config = TASK_CONFIGS[task]
    archive = task_states_file(task, client.model_id)
    if not archive.is_file():
        raise FileNotFoundError(f"no archive of the task's states at {archive}; it is never built here")
    prefix = instruction_header(main.data, config.introduction, with_pictures=False)
    states = mental_states.prepare(client, prefix, main.data["queries"], main.data.get("groups", []), source.agent,
                                   archive, dict(task=task))
    if states != main.task_states:
        raise ValueError(f"{archive} is not the states the batch's inference saved")
    ids = [row["id"] for row in rows]
    index = [main.ids.index(trial) for trial in ids]
    names = sorted(main.models, key=CANDIDATE_ORDER.index)
    texts, indices = _reading_inputs(rows, names)
    weights = {name: [[1.0] if texts[i][name] else [] for i in range(len(ids))] for name in names}
    start_run(out, client.run)
    failures = []
    models = format_models(client, LIKELIHOODS[MAIN_LIKELIHOOD], ids, [source.headers[i] for i in index], names,
                           weights, texts, indices, states["states"], source.agent, failures, ROW,
                           dict(task=task, likelihood=MAIN_LIKELIHOOD))
    save(out / "likelihoods.json", dict(ids=ids, likelihood=MAIN_LIKELIHOOD, models=models))
    save(out / "diagnostics.json", dict(failures=failures,
                                        requests=dict(transport_failures=client.stats.transport_failures)))
    return models


def _posterior_kept(models, states):
    """Return format -> per trial, whether the format's model has a posterior at gamma = 1 (component 7)."""
    return {name: [bool(model) and bayesian.format_posteriors(model, [states], REFERENCE_GAMMA) is not None
                   for model in rows] for name, rows in models.items()}


def _only(models, keep):
    return {name: [model if keep[name][i] else None for i, model in enumerate(rows)] for name, rows in models.items()}


def _trial_errors(rows, means, columns, tags):
    """Return each trial's mean absolute error over columns (None without a prediction)."""
    result = []
    for row, target in zip(rows, means, strict=True):
        pairs = [(row[tags[c]], target[c]) for c in columns if row and row[tags[c]] is not None
                 and np.isfinite(target[c])]
        result.append(float(np.mean([abs(p - t) for p, t in pairs])) if pairs else None)
    return result


def compare(task, base):
    """Compare the hand-filled readings' predictions (base/inference/likelihoods.json) with the batch's VLM readings
    (the saved main inference) on the same trials, against the participants' means, and write base/comparison/.

    Rows (components 7-8 by infer_mental_states.predict, gamma = 1; formats mixed with equal weights):
    - truth/matched_formats_mixed and vlm/matched_formats_mixed: per trial, only the formats with a posterior on both
      sides, so both mix the same formats (a trial with none is left out of both rows);
    - truth/all_formats_mixed: every format with a posterior on the truth side (a side number);
    - vlm/all_formats_mixed: the main model's row, checked to equal its saved row on these trials;
    - per format, truth/<format> and vlm/<format>, each on the trials where both sides have that format's posterior.
    Scored by evaluation.scoring.score over the selected trials (r, MAE and R² with 95% bootstrap intervals; paired
    differences truth minus vlm for the matched mixtures and per format, with intervals from the same draws), plus each
    trial's MAE per headline scope. Return the comparison record (also saved as comparison.json, with summary.md)."""
    main = saved.load(task)
    rows = json.loads((base / "readings.json").read_text())["rows"]
    inferred = json.loads((base / "inference/likelihoods.json").read_text())
    ids = [row["id"] for row in rows]
    if inferred["ids"] != ids or inferred["likelihood"] != MAIN_LIKELIHOOD:
        raise ValueError(f"{base / 'inference/likelihoods.json'} is not over the imported readings' trials")
    index = [main.ids.index(trial) for trial in ids]
    names = sorted(main.models, key=CANDIDATE_ORDER.index)
    sides = {TRUTH: inferred["models"], VLM: {name: [main.models[name][i] for i in index] for name in names}}
    if sorted(sides[TRUTH], key=CANDIDATE_ORDER.index) != names:
        raise ValueError("the hand-filled readings' formats are not the main model's")
    kept = {side: _posterior_kept(models, main.states) for side, models in sides.items()}
    both = {name: [a and b for a, b in zip(kept[TRUTH][name], kept[VLM][name], strict=True)] for name in names}
    queries = main.data["queries"]
    questions = list(forced_choice.choices(queries, main.data.get("groups", [])))
    failures = []

    def convert(row, i, answers, gamma=None):
        result = rating_scale(answers, questions, queries)
        if answers is not None and result is None:
            failures.append(dict(kind="zero_distribution_mass", trial=ids[i], method=row))
        return result

    def rows_of(models, selection):
        fallbacks = []
        grid = predict(models, main.states, None, ids, {}, convert, [selection], gammas=(REFERENCE_GAMMA,),
                       failures=fallbacks)
        return grid[selection][REFERENCE_GAMMA], {f["trial"] for f in fallbacks}

    series, notes = {}, []
    for side, models in sides.items():
        values, fallback = rows_of(models, MIXED)
        series[f"{side}/{MIXED}"] = values
        notes.extend(dict(kind="prior_fallback", side=side, row=MIXED, trial=t) for t in fallback)
        values, fallback = rows_of(_only(models, both), MIXED)
        # A trial with no format on both sides is predicted from the prior by predict; it is left out instead.
        series[f"{side}/{MATCHED}"] = [None if t in fallback else v for t, v in zip(ids, values, strict=True)]
        notes.extend(dict(kind="no_format_on_both_sides", side=side, trial=t) for t in fallback)
        for name in names:
            values, _ = rows_of(_only(models, both), name)
            series[f"{side}/{name}"] = [v if both[name][i] else None for i, v in enumerate(values)]
    mismatch = [t for t, new, old in zip(ids, series[f"{VLM}/{MIXED}"], [main.rows[i] for i in index], strict=True)
                if not saved.same_row(new, old)]
    if mismatch:
        raise ValueError(f"recomputing the main model's row of {task} on trials {mismatch} does not give its saved row")
    for i, trial in enumerate(ids):
        for side in sides:
            own = [n for n in names if kept[side][n][i]]
            matched = [n for n in names if both[n][i]]
            if own != matched:
                notes.append(dict(kind="formats_left_out_of_matched", side=side, trial=trial,
                                  left_out=[n for n in own if n not in matched]))
    contrasts = [(f"{TRUTH}/{MATCHED}", f"{VLM}/{MATCHED}")] + [(f"{TRUTH}/{n}", f"{VLM}/{n}") for n in names]
    out = base / "comparison"
    data = dict(main.data, trials=[main.data["trials"][i] for i in index])
    tags = main.tags
    aligned = {name: [row or dict.fromkeys(tags) for row in values] for name, values in series.items()}
    scores = score(out, data, main.human, aligned, failures, contrasts)
    _, means = participant_targets(data, main.human)
    scopes = {}
    for scope in headline_scopes(data):
        columns = [tags.index(tag) for tag in scope_tags(data, scope)]
        finite = np.isfinite(means[:, columns])
        metrics = {}
        for name, values in series.items():
            predicted = np.array([[row[tags[c]] if row else None for c in columns] for row in values], dtype=float)
            metrics[name] = dict(scores[scope]["metrics"][name], n=int((np.isfinite(predicted) & finite).sum()),
                                 trials=sum(v is not None for v in values))
        per_trial = {name: _trial_errors(values, means, columns, tags) for name, values in series.items()}
        scopes[scope] = dict(metrics=metrics, paired=scores[scope]["paired"],
                             per_trial={str(t): {name: per_trial[name][i] for name in series}
                                        for i, t in enumerate(ids)})
    record = dict(task=task, trials=ids, truth_run=truth_run(task), batch_inference_run=inference_run(task),
                  formats={str(t): dict(truth=[n for n in names if kept[TRUTH][n][i]],
                                        vlm=[n for n in names if kept[VLM][n][i]],
                                        matched=[n for n in names if both[n][i]]) for i, t in enumerate(ids)},
                  scopes=scopes, spread=reading_spread(main, data, sides, ids, index, names, convert),
                  values=dict(tags=tags, spans=spans(data), human=np.where(np.isfinite(means), means, None).tolist(),
                              rows={name: [[row[tag] for tag in tags] if row else None for row in series[name]]
                                    for name in TOTAL_ROWS}),
                  notes=notes, failures=failures)
    save(out / "comparison.json", record)
    save_text(out / "summary.md", comparison_markdown(record))
    return record


def _single_rows(model, states, convert, i):
    """Return one answer row per reading of model (one format in one trial) that has a posterior: components 7-8 on
    that reading alone (gamma = 1), on the participants' scale."""
    if not model:
        return []
    result = []
    for record in model[0]["readings"]:
        if record["posterior"] is None:
            continue
        alone = [dict(readings=[dict(record, weight=1.0)], posterior=record["posterior"])]
        posteriors = bayesian.format_posteriors(alone, [states], REFERENCE_GAMMA)
        row = convert("single_reading", i, bayesian.posterior_answers([posteriors], [states]))
        if row is not None:
            result.append(row)
    return result


def reading_spread(main, data, sides, ids, index, names, convert):
    """Return, per headline scope, how far the single-reading predictions of one trial lie apart: per trial and
    question, max - min over the readings' own predictions (_single_rows), averaged over the trial-question cells with
    at least two readings. Sets of readings, per trial:
    - truth: the hand-filled readings (one per format) of the formats where the VLM's reading 0 also has a posterior;
    - vlm_reading_0: the VLM's reading 0 of the same formats (as many readings as truth);
    - truth_all: every hand-filled reading with a posterior;
    - vlm_all: every valid VLM reading of every format with a posterior (up to 3 per format).
    Each set gives mean (the mean max - min), cells and readings_per_cell (their mean count of readings)."""
    source = saved.readings(main)
    tags = main.tags

    def zero(name, k):
        """The VLM's reading 0 of format name in trial k, as a model, or None when reading 0 was dropped."""
        model, positions = sides[VLM][name][k], source.indices[name][index[k]]
        if not model or READING_INDEX not in positions:
            return None
        return [dict(model[0], readings=[model[0]["readings"][positions.index(READING_INDEX)]])]

    sets = {key: [] for key in ("truth", "vlm_reading_0", "truth_all", "vlm_all")}
    for k in range(len(ids)):
        truth = {n: _single_rows(sides[TRUTH][n][k], main.states, convert, k) for n in names}
        first = {n: _single_rows(zero(n, k), main.states, convert, k) for n in names}
        shared = [n for n in names if truth[n] and first[n]]
        sets["truth"].append([row for n in shared for row in truth[n]])
        sets["vlm_reading_0"].append([row for n in shared for row in first[n]])
        sets["truth_all"].append([row for n in names for row in truth[n]])
        sets["vlm_all"].append([row for n in names for row in _single_rows(sides[VLM][n][k], main.states, convert, k)])
    result = {}
    for scope in headline_scopes(data):
        chosen = scope_tags(data, scope)
        result[scope] = {}
        for key, trials in sets.items():
            spreads, counts = [], []
            for rows in trials:
                for tag in chosen:
                    values = [row[tag] for row in rows if row[tag] is not None]
                    if len(values) >= 2:
                        spreads.append(max(values) - min(values))
                        counts.append(len(values))
            result[scope][key] = dict(mean=float(np.mean(spreads)) if spreads else None, cells=len(spreads),
                                      readings_per_cell=float(np.mean(counts)) if counts else None)
    return result


# The rows compared over all tasks (total): the matched mixtures and the truth side with all its formats.
TOTAL_ROWS = (f"{TRUTH}/{MATCHED}", f"{VLM}/{MATCHED}", f"{TRUTH}/{MIXED}", f"{VLM}/{MIXED}")
# Every task's ratings fit in this many columns of the total's trial-by-question matrix (baker1 has six questions).
TOTAL_COLUMNS = 6


def spans(data):
    """Return each question's scale span: 1 for a question of a distribution group (a probability), else max - min."""
    distribution = {tag for group in data.get("groups", []) if group.get("kind", "distribution") == "distribution"
                    for tag in group["tags"]}
    return {q["tag"]: 1 if q["tag"] in distribution else q["max"] - q["min"] for q in data["queries"]}


def total(tasks):
    """Score the matched mixtures over every rating of the given tasks' comparisons together, each rating divided by
    its question's span (spans), so that 0-100, 1-7 and probability ratings share one unit: one trial-by-question
    matrix (NaN-padded to TOTAL_COLUMNS) scored by evaluation.scoring.summarize (r and MAE, 95% intervals from 10,000
    bootstrap draws over the trials of all tasks, seed 0; the paired difference truth minus vlm from the same draws).
    Every rating weighs the same, so a baker1 trial (6 ratings) weighs more than a Wu trial (1). r pools the tasks, so
    it also reflects differences between tasks. Also return the spread (reading_spread) over every trial-question cell
    of the tasks in span units, and the translator's counts summed over the tasks. Save total.json in the case folder."""
    human, rows, trials, spread = [], {name: [] for name in TOTAL_ROWS}, [], {}
    translation = Counter()
    for task in tasks:
        record = json.loads((case_folder(task) / "comparison/comparison.json").read_text())
        values = record["values"]
        span = np.array([values["spans"][tag] for tag in values["tags"]], dtype=float)
        pad = [np.nan] * (TOTAL_COLUMNS - len(span))
        human.extend(list(np.array(h, dtype=float) / span) + pad for h in values["human"])
        for name in TOTAL_ROWS:
            rows[name].extend(list(np.array(r if r else [None] * len(span), dtype=float) / span) + pad
                              for r in values["rows"][name])
        trials.extend(f"{task}/{t}" for t in record["trials"])
        data = TASK_CONFIGS[task].loader.load(task)
        for scope, sets in record["spread"].items():
            scale = spans(data)[scope_tags(data, scope)[0]]
            for key, s in sets.items():
                if s["mean"] is not None:
                    entry = spread.setdefault(key, dict(weighted=0.0, cells=0, readings=0.0))
                    entry["weighted"] += s["mean"] / scale * s["cells"]
                    entry["cells"] += s["cells"]
                    entry["readings"] += s["readings_per_cell"] * s["cells"]
        path = case_folder(task) / "translation/summary.json"
        if path.is_file():
            summary = json.loads(path.read_text())["all"]
            translation.update({f"leaves_{k}": v for k, v in summary["counts"].items()})
            translation.update({f"{tag}_{k}": v for tag, c in summary["by_tag"].items() for k, v in c.items()})
            translation.update({f"agent_path_{k}": v for k, v in summary["agent_path"].items()
                                if k not in ("error", "distance")})
            translation.update(readings=summary["readings"], untranslated=summary["untranslated"])
    failures = []
    observed = np.array(human, dtype=float)
    predictors = {name: np.array(values, dtype=float) for name, values in rows.items()}
    scored = summarize(observed, predictors, failures, "total", [(f"{TRUTH}/{MATCHED}", f"{VLM}/{MATCHED}")])
    n = {name: int((np.isfinite(v) & np.isfinite(observed)).sum()) for name, v in predictors.items()}
    graded = sum(translation[f"leaves_{o}"] for o in OUTCOMES if o != "given")
    agent = translation["agent_path_leaves"] + translation["agent_path_extra"]
    result = dict(tasks=list(tasks), trials=trials, unit="share of each question's scale span",
                  metrics={name: dict(scored["metrics"][name], n=n[name]) for name in TOTAL_ROWS},
                  paired=scored["paired"],
                  spread={key: dict(mean=e["weighted"] / e["cells"], cells=e["cells"],
                                    readings_per_cell=e["readings"] / e["cells"]) for key, e in spread.items()},
                  translation=dict(translation, correct_of_graded=translation["leaves_correct"] / graded if graded
                                   else None,
                                   agent_path_error=(agent - translation["agent_path_correct"]) / agent if agent
                                   else None),
                  failures=failures)
    save(output_folder() / "total.json", result)
    return result


def _number(value):
    return "—" if value is None else f"{value:.3f}"


def _interval(values):
    point, low, high = values
    return f"{_number(point)} [{_number(low)}, {_number(high)}]"


def comparison_markdown(record):
    """Return the comparison record (compare) as Markdown tables."""
    lines = [f"# {record['task']}: hand-filled readings against the batch's VLM readings", "",
             f"Trials: {', '.join(map(str, record['trials']))}. Truth run {record['truth_run']}; VLM side from "
             f"{record['batch_inference_run']}. Differences are truth minus vlm (negative MAE: the truth predicts "
             "better).", ""]
    for scope, result in record["scopes"].items():
        lines += [f"## {scope}", "", "| Series | Trials | n | r [95%] | MAE [95%] |", "| --- | --- | --- | --- | --- |"]
        for name, m in result["metrics"].items():
            lines.append(f"| {name} | {m['trials']} | {m['n']} | {_interval(m['r'])} | {_interval(m['mae'])} |")
        lines += ["", "| Paired difference | r [95%] | MAE [95%] |", "| --- | --- | --- |"]
        for name, m in result["paired"].items():
            lines.append(f"| {name} | {_interval(m['r'])} | {_interval(m['mae'])} |")
        shown = [f"{TRUTH}/{MATCHED}", f"{VLM}/{MATCHED}", f"{TRUTH}/{MIXED}", f"{VLM}/{MIXED}"]
        lines += ["", "| Trial | " + " | ".join(shown) + " |", "| --- |" + " --- |" * len(shown)]
        for trial, errors in result["per_trial"].items():
            lines.append(f"| {trial} | " + " | ".join(_number(errors[name]) for name in shown) + " |")
        lines.append("")
    lines += ["## Spread of the single-reading predictions", "",
              "Per trial and question, max - min over the readings' own predictions, averaged over the cells with "
              "at least two readings. truth and vlm_reading_0 use the same formats per trial.", "",
              "| Scope | Readings | Mean max - min | Cells | Readings per cell |", "| --- | --- | --- | --- | --- |"]
    for scope, sets in record["spread"].items():
        for key, s in sets.items():
            lines.append(f"| {scope} | {key} | {_number(s['mean'])} | {s['cells']} | {_number(s['readings_per_cell'])} |")
    lines.append("")
    left_out = [n for n in record["notes"] if n["kind"] != "prior_fallback"]
    if left_out:
        lines += ["Formats or trials left out of the matched rows:", ""]
        lines += [f"- {json.dumps(n)}" for n in left_out] + [""]
    return "\n".join(lines)


def translate(task, client, rows, out):
    """Translate every hand-filled reading of rows (import_task, all filled and accepted) of task into its scene in
    TRANSLATION_MODE (scene_translation.translate_trials, at the main model's position of reading 0 in the run
    TRANSLATION_RUN), grade each translation against the trial's true scene (translation_grader.grade) and save
    translations.json, grades.json, diagnostics.json, summary.json and run.json under out. Return the summary."""
    require_complete(task, rows)
    if client.run != TRANSLATION_RUN:
        raise ValueError(f"the case study's translation run is {TRANSLATION_RUN}, not {client.run}")
    folder = load_batch(task)
    every = saved_inputs(task, folder)
    ids = [row["id"] for row in rows]
    index = [every.ids.index(trial) for trial in ids]
    candidates, _ = _formats(folder)
    names = list(every.names)
    texts, indices = _reading_inputs(rows, names)
    given = Inputs(ids=ids, trials=[every.trials[i] for i in index], headers=[every.headers[i] for i in index],
                   readings=texts, indices=indices,
                   formats=[{name: candidates[trial].get(name) for name in names} for trial in ids], names=names)
    start_run(out, client.run)
    failures = []
    translations = translate_trials(client, task, given, TRANSLATION_MODE, failures, dict(task=task))
    trials = dict(zip(ids, given.trials, strict=True))
    grades = [dict(id=row["id"], readings={name: [grade(task, trials[row["id"]], record) for record in records]
                                           for name, records in row["readings"].items()}) for row in translations]
    sources = {name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
               for name, module in (("scene_translation", scene_translation), ("translation_grader", grader))}
    save(out / "translations.json", dict(ids=ids, mode=TRANSLATION_MODE, source_sha256=sources,
                                         translations=translations))
    save(out / "grades.json", dict(ids=ids, mode=TRANSLATION_MODE, source_sha256=sources, grades=grades))
    save(out / "diagnostics.json", failures)
    summary = translation_summary(task, grades)
    save(out / "summary.json", summary)
    return summary


def translation_summary(task, grades):
    """Sum the grades (translate) over the readings: outcome counts, by tag, the agent path, untranslated readings,
    in all and per format; share correct = correct / every graded leaf (given leaves left out)."""
    def total(items):
        counts = Counter()
        agent = Counter()
        tags = {tag: Counter() for tag in TAG_OUTCOMES}
        untranslated = 0
        for g in items:
            if g["counts"] is None:
                untranslated += 1
                continue
            counts.update(g["counts"])
            agent.update({k: g["agent_path"][k] for k in (*OUTCOMES[:-1], "leaves")})
            for tag in TAG_OUTCOMES:
                tags[tag].update({k: v for k, v in g["by_tag"][tag].items() if k != "correct_share"})
        graded = sum(counts[o] for o in OUTCOMES if o != "given")
        agent_total = agent["leaves"] + agent["extra"]
        return dict(readings=len(items), untranslated=untranslated, counts=dict(counts),
                    correct_of_graded=counts["correct"] / graded if graded else None,
                    by_tag={tag: dict(c) for tag, c in tags.items()},
                    agent_path=dict(agent, error=(agent_total - agent["correct"]) / agent_total if agent_total
                                    else None))

    every = [g for row in grades for gs in row["readings"].values() for g in gs]
    by_format = {name: total([g for row in grades for g in row["readings"].get(name, [])])
                 for name in CANDIDATE_ORDER}
    return dict(task=task, run=TRANSLATION_RUN, mode=TRANSLATION_MODE, all=total(every), by_format=by_format)


def overview():
    """Write summary.md in the case folder from every task's comparison.json and translation/summary.json found:
    per task and headline scope, the matched mixtures' MAE on both sides and their paired difference, the truth side
    with all its formats, and the translator's error on the hand-filled readings. Return the Markdown."""
    lines = ["# Hand-filled readings (truth in formats): overview", "",
             "MAE over the selected trials' ratings, 95% bootstrap intervals over trials; difference = truth minus vlm "
             "on the same formats per trial (negative: the true values predict better).", "",
             "| Task | Scope | Trials | truth MAE | vlm MAE | truth minus vlm MAE | truth r | vlm r | truth, all its formats MAE |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    spread = ["", "Spread of the single-reading predictions (mean max - min per trial and question; truth and "
              "vlm_reading_0 over the same formats):", "",
              "| Task | Scope | truth | vlm_reading_0 | vlm_all | truth_all |", "| --- | --- | --- | --- | --- | --- |"]
    translated = ["", "Scene translation of the hand-filled readings (one_request), graded against the true scenes:", "",
                  "| Task | Readings | Untranslated | Correct of graded leaves | Agent path error |",
                  "| --- | --- | --- | --- | --- |"]
    for task in TASKS:
        path = case_folder(task) / "comparison/comparison.json"
        if path.is_file():
            record = json.loads(path.read_text())
            for scope, result in record["scopes"].items():
                m, p = result["metrics"], result["paired"][f"{TRUTH}/{MATCHED} minus {VLM}/{MATCHED}"]
                truth, vlm, every = m[f"{TRUTH}/{MATCHED}"], m[f"{VLM}/{MATCHED}"], m[f"{TRUTH}/{MIXED}"]
                lines.append(f"| {task} | {scope} | {truth['trials']} | {_interval(truth['mae'])} | "
                             f"{_interval(vlm['mae'])} | {_interval(p['mae'])} | {_number(truth['r'][0])} | "
                             f"{_number(vlm['r'][0])} | {_number(every['mae'][0])} |")
            for scope, sets in record["spread"].items():
                spread.append(f"| {task} | {scope} | " + " | ".join(
                    _number(sets[key]["mean"]) for key in ("truth", "vlm_reading_0", "vlm_all", "truth_all")) + " |")
        path = case_folder(task) / "translation/summary.json"
        if path.is_file():
            summary = json.loads(path.read_text())["all"]
            translated.append(f"| {task} | {summary['readings']} | {summary['untranslated']} | "
                              f"{_number(summary['correct_of_graded'])} | {_number(summary['agent_path']['error'])} |")
    every = []
    path = output_folder() / "total.json"
    if path.is_file():
        result = json.loads(path.read_text())
        m, p = result["metrics"], result["paired"][f"{TRUTH}/{MATCHED} minus {VLM}/{MATCHED}"]
        every = ["", f"Total over {', '.join(result['tasks'])} ({len(result['trials'])} trials), every rating divided by "
                     "its question's scale span:", "",
                 "| Series | n | r [95%] | MAE [95%] |", "| --- | --- | --- | --- |"]
        every += [f"| {name} | {v['n']} | {_interval(v['r'])} | {_interval(v['mae'])} |" for name, v in m.items()]
        every += [f"| truth minus vlm, matched | | {_interval(p['r'])} | {_interval(p['mae'])} |", "",
                  "| Spread readings | Mean max - min (span units) | Cells | Readings per cell |",
                  "| --- | --- | --- | --- |"]
        every += [f"| {k} | {_number(s['mean'])} | {s['cells']} | {_number(s['readings_per_cell'])} |"
                  for k, s in result["spread"].items()]
        tr = result["translation"]
        if tr.get("readings"):
            every += ["", f"Translator, all tasks: {tr['readings']} readings, {tr['untranslated']} untranslated; "
                          f"stated {tr['stated_correct']} correct / {tr['stated_wrong']} wrong / {tr['stated_extra']} "
                          f"extra; filled in {tr['filled_in_correct']} / {tr['filled_in_wrong']} / "
                          f"{tr['filled_in_extra']}; blank {tr['leaves_blank']}, missing {tr['leaves_missing']}; "
                          f"correct of graded {_number(tr['correct_of_graded'])}; agent path error "
                          f"{_number(tr['agent_path_error'])}."]
    text = "\n".join(lines + spread + translated + every) + "\n"
    save_text(output_folder() / "summary.md", text)
    return text
