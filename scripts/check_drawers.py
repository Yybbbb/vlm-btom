"""Draw every trial's true scene for wu1, wu2, baker1, aboody1 and aboody2 (ablations_0_3.drawing) and compare each
drawing with the real picture; then draw a few misreads of every trial and record how much each raises the error over
the true scene of the same trial. Write results.json, report.md and side-by-side pictures of the worst cases to
outputs/_records/2026-12-05/drawer_check/.

RGB tasks (wu1, wu2, baker1) are compared with rgb_error (scene_reading/comparison.py, the baker1 reader's metric) and
two plain per-pixel differences: the mean absolute difference over pixels and channels (0 to 1) and the fraction of
pixels with any channel different. The aboody drawings are class pictures; they are compared with class_error (the
aboody readers' metric) and the fraction of pixels whose class differs.

The Wu truth is decoded from the stimuli with Arial (tasks/wu.py truth); the decoded Wu 1 truth is checked frame by
frame against the authors' action definitions (scene_reading/wu/pixel_check.py), and any disagreement, or a Wu 2 panel
value that was not read, stops the script.
"""
import copy
import json
from datetime import date

import numpy as np
import PIL
from PIL import Image, ImageDraw, features

from vlmbtom.ablations_0_3 import drawing
from vlmbtom.config import ROOT
from vlmbtom.scene_reading.comparison import class_error, rgb_error
from vlmbtom.scene_reading.wu import render as wu_render
from vlmbtom.scene_reading.wu.pixel_check import _authored_display
from vlmbtom.tasks import aboody, baker, wu
from vlmbtom.tasks.aboody import FIELD_HEIGHT, FIELD_WIDTH

OUT = ROOT / "outputs/_records/2026-12-05/drawer_check"
RGB_TASKS = ("wu1", "wu2", "baker1")
CLASS_TASKS = ("aboody1", "aboody2")
TASKS = (*RGB_TASKS, *CLASS_TASKS)
WORST_SHOWN = 2
NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))
EGG_RING = 2
# Colours that show the class pictures of the aboody drawings (class number -> RGB).
CLASS_COLOURS = [(255, 255, 255), (230, 160, 40), (60, 60, 230), (20, 20, 20), (60, 170, 60), (200, 40, 160)]


def check_wu_truth(task, trials):
    """Raise ValueError when a decoded Wu truth disagrees with the authors' definitions (Wu 1, every field of every
    frame) or holds a panel value that was not read (Wu 2). Return the number of frames checked against definitions."""
    checked = 0
    if task == "wu1":
        _, definitions = wu.trials(1)
        by_number = {d["num"]: d for d in definitions}
        for trial in trials:
            truth = trial["truth"]
            authored = list(_authored_display(by_number[trial["id"]], wu.authored_grid(1, trial["id"])))
            if len(authored) != len(truth["frames"]):
                raise ValueError(f"wu1 trial {trial['id']}: {len(authored)} authored frames, {len(truth['frames'])} decoded")
            for index, (state, frame, shown) in enumerate(zip(authored, truth["frames"], truth["display"])):
                decoded = {**frame, **shown, "goal": truth["goal"]}
                for key in ("red", "blue", "goal", "boxes", "held", "time_left", "result"):
                    a, b = state[key], decoded[key]
                    if key in ("boxes", "held"):
                        a, b = sorted(a), sorted(b)
                    if a != b:
                        raise ValueError(f"wu1 trial {trial['id']} frame {index}: decoded {key} {b} but authored {a}")
                checked += 1
    for trial in trials:
        for index, shown in enumerate(trial["truth"]["display"]):
            if type(shown["time_left"]) is not int or shown["result"] not in (None, "SUCCESS", "FAIL"):
                raise ValueError(f"{task} trial {trial['id']} frame {index}: panel read as {shown}")
    return checked


def load_trials(task):
    """Return the trials of task from its loader."""
    if task in ("wu1", "wu2"):
        return wu.load(task)["trials"]
    if task == "baker1":
        return baker.load(task)["trials"]
    return aboody.load(task)["trials"]


def measure(task, drawn, real):
    """Return the comparison of one drawing with its real picture as a dict of numbers."""
    if drawn.size != real.size or drawn.mode != real.mode:
        raise ValueError(f"{task}: drawing {drawn.size} {drawn.mode} but picture {real.size} {real.mode}")
    a, b = np.asarray(real).astype(int), np.asarray(drawn).astype(int)
    if task in CLASS_TASKS:
        return dict(class_error=class_error(a, b), changed_fraction=float(np.mean(a != b)))
    difference = np.abs(a - b)
    changed = difference.max(axis=2) > 0
    result = dict(rgb_error=rgb_error(real, drawn), mean_abs_rgb=float(difference.mean() / 255),
                  changed_fraction=float(changed.mean()))
    if task in ("wu1", "wu2"):
        panel = real.width - wu_render.SIDEBAR_WIDTH
        result.update(changed_pixels_grid=int(changed[:, :panel].sum()), changed_pixels_panel=int(changed[:, panel:].sum()))
    return result


def errors(task, drawings, reals):
    """Return the task's metric (rgb_error or class_error) of each drawing against its real picture."""
    if task in CLASS_TASKS:
        return [class_error(np.asarray(r).astype(int), np.asarray(d).astype(int)) for d, r in zip(drawings, reals)]
    return [rgb_error(r, d) for d, r in zip(drawings, reals)]


def side_by_side(task, drawn, real, path):
    """Save real picture, drawing and their difference side by side to path (class pictures in CLASS_COLOURS)."""
    if task in CLASS_TASKS:
        palette = np.array(CLASS_COLOURS, dtype=np.uint8)
        a, b = np.asarray(real), np.asarray(drawn)
        pictures = [Image.fromarray(palette[a]), Image.fromarray(palette[b]),
                    Image.fromarray(np.where((a != b)[..., None], 0, 255).astype(np.uint8).repeat(3, axis=2))]
    else:
        difference = np.abs(np.asarray(real).astype(int) - np.asarray(drawn).astype(int)).max(axis=2)
        pictures = [real, drawn, Image.fromarray((255 - difference).astype(np.uint8)).convert("RGB")]
    width, height = real.size
    label = 18
    canvas = Image.new("RGB", (3 * width + 20, height + label), "white")
    pen = ImageDraw.Draw(canvas)
    for index, (picture, name) in enumerate(zip(pictures, ("real picture", "drawing of the true scene", "difference"))):
        canvas.paste(picture.convert("RGB"), (index * (width + 10), label))
        pen.text((index * (width + 10), 2), name, fill="black")
    canvas.save(path)


def stats(values):
    return dict(mean=float(np.mean(values)), max=float(np.max(values)))


# Misreads: each function returns {name: misread scene, or None where the misread does not apply to the trial}.

def _step(cell, free):
    """Return the first neighbour of cell for which free(neighbour) holds, or None."""
    for dx, dy in NEIGHBOURS:
        moved = [cell[0] + dx, cell[1] + dy]
        if free(moved):
            return moved
    return None


def wu_misreads(scene):
    width, height = scene["grid"]["width"], scene["grid"]["height"]
    middle = len(scene["frames"]) // 2
    inside = lambda c: 0 <= c[0] < width and 0 <= c[1] < height
    misreads = {}
    player = copy.deepcopy(scene)
    player["frames"][middle]["red"] = _step(scene["frames"][middle]["red"], inside)
    misreads["red player one cell off in one frame"] = player if player["frames"][middle]["red"] else None
    held = [tuple(cell) for cell in scene["display"][middle]["held"]]
    occupied = {tuple(track[middle]) for track in scene["box_tracks"]}
    box = None
    for index, track in enumerate(scene["box_tracks"]):
        target = _step(track[middle], lambda c: inside(c) and tuple(c) not in occupied)
        if tuple(track[middle]) not in held and target:
            box = copy.deepcopy(scene)
            box["box_tracks"][index][middle] = target
            box["display"][middle]["boxes"] = [t[middle] for t in box["box_tracks"]]
            break
    misreads["box one cell off in one frame"] = box
    misreads["one wall missing"] = dict(copy.deepcopy(scene), walls=scene["walls"][1:]) if scene["walls"] else None
    time = copy.deepcopy(scene)
    time["display"][middle]["time_left"] += 1
    misreads["time left +1 in one frame"] = time
    result = copy.deepcopy(scene)
    result["display"][-1]["result"] = {"SUCCESS": "FAIL", "FAIL": "SUCCESS"}[scene["display"][-1]["result"]]
    misreads["result flipped"] = result
    return misreads


def baker_misreads(scene):
    path = scene["path"]
    last_move = max(i for i in range(1, len(path)) if path[i] != path[i - 1])
    short = copy.deepcopy(scene)
    short["path"] = [*path[:last_move], *[list(path[last_move - 1])] * (len(path) - last_move)]
    cells = {t["cuisine"]: t["cell"] for t in scene["trucks"]}
    misreads = {"stops one step short": short, "eating flipped": dict(copy.deepcopy(scene), eating=not scene["eating"])}
    if cells["Lebanese"]:
        misreads["Lebanese truck read as Mexican"] = dict(copy.deepcopy(scene), trucks=[
            dict(cuisine="Korean", cell=cells["Korean"]), dict(cuisine="Lebanese", cell=None),
            dict(cuisine="Mexican", cell=cells["Lebanese"])])
        misreads["Korean and Lebanese trucks swapped"] = dict(copy.deepcopy(scene), trucks=[
            dict(cuisine="Korean", cell=cells["Lebanese"]), dict(cuisine="Lebanese", cell=cells["Korean"]),
            dict(cuisine="Mexican", cell=cells["Mexican"])])
    else:
        misreads["Lebanese truck read as Mexican"] = misreads["Korean and Lebanese trucks swapped"] = None
    reordered = copy.deepcopy(scene)
    reordered["trucks"].reverse()
    reordered["parking_spots"].reverse()
    misreads["lists reversed (same content, not a misread)"] = reordered
    return misreads


def egg_misreads(scene):
    side = scene["choice"]
    field = scene[side]
    prize = field["prize_node"]
    occupied = {(x, y) for _, x, y in field["eggs"]}
    other = next(egg for egg in field["eggs"] if egg[0] != prize)
    target = _step(other[1:], lambda c: 0 <= c[0] < FIELD_WIDTH and 0 <= c[1] < FIELD_HEIGHT and tuple(c) not in occupied)
    moved = None
    if target:
        moved = copy.deepcopy(scene)
        moved[side]["eggs"][field["eggs"].index(other)] = [other[0], *target]
    prize_moved = copy.deepcopy(scene)
    prize_moved[side]["prize_node"] = other[0]
    return {"egg one cell off": moved, "prize on another egg": prize_moved,
            "wrong choice": dict(copy.deepcopy(scene), choice={"left": "right", "right": "left"}[side])}


def pirate_misreads(scene):
    island = {tuple(c) for c in scene["land"]} | {tuple(scene["beach"])}
    misreads = {}
    for key, other in (("ship", "map"), ("map", "ship")):
        target = _step(scene[key], lambda c: 0 <= c[0] < scene["width"] and 0 <= c[1] < scene["height"]
                       and tuple(c) not in island and c != scene[other])
        misreads[f"{key} one cell off"] = dict(copy.deepcopy(scene), **{key: target}) if target else None
    misreads["wrong route"] = dict(copy.deepcopy(scene), fetched_map=not scene["fetched_map"])
    return misreads


MISREADS = dict(wu1=wu_misreads, wu2=wu_misreads, baker1=baker_misreads, aboody1=egg_misreads, aboody2=pirate_misreads)


def discriminate(task, trial, scene, reals, base):
    """Return each misread's paired increase over the true scene's errors base on trial, per misread name."""
    rows = {}
    for name, misread in MISREADS[task](scene).items():
        if misread is None:
            rows[name] = dict(applies=False)
            continue
        try:
            wrong = errors(task, drawing.draw(task, trial, misread), reals)
        except ValueError as error:
            rows[name] = dict(applies=True, rejected=str(error))
            continue
        increases = [w - b for w, b in zip(wrong, base)]
        rows[name] = dict(applies=True, increase=max(increases), picture=int(np.argmax(increases)),
                          mean_increase=float(np.mean(increases)), any_decrease=bool(min(increases) < 0))
    return rows


def ring_overlap(drawn, real):
    """Return the intersection over union of the aboody1 prize-ring class in the drawing and in the real picture."""
    a, b = np.asarray(drawn) == EGG_RING, np.asarray(real) == EGG_RING
    return float((a & b).sum() / max((a | b).sum(), 1))


def check(task):
    """Draw and compare every trial of task and its misreads. Return the task's results and its per-trial records."""
    trials = load_trials(task)
    extra = {}
    if task == "wu1":
        extra["frames_checked_against_authored_definitions"] = check_wu_truth(task, trials)
    elif task == "wu2":
        check_wu_truth(task, trials)
    records = []
    for trial in trials:
        scene = drawing.true_scene(task, trial)
        drawings = drawing.draw(task, trial, scene)
        reals = drawing.real_pictures(task, trial)
        paths = [str(p) for p in [*trial["images"], *trial.get("question_images", ())]]
        pictures = [dict(picture=paths[i], question=i >= len(trial["images"]), **measure(task, d, r))
                    for i, (d, r) in enumerate(zip(drawings, reals))]
        base = errors(task, drawings, reals)
        record = dict(trial=trial["id"], pictures=pictures, misreads=discriminate(task, trial, scene, reals, base))
        if task == "aboody1":
            record["prize_ring_iou"] = ring_overlap(drawings[0], reals[0])
        records.append(record)
    main = "class_error" if task in CLASS_TASKS else "rgb_error"
    rows = [(p[main], record["trial"], index) for record in records for index, p in enumerate(record["pictures"])]
    keys = [k for k in records[0]["pictures"][0] if k not in ("picture", "question")]
    floor = [value for value, _, _ in rows]
    summary = dict(trials=len(records), pictures=len(rows), metric=main, **extra,
                   statistics={k: stats([p[k] for r in records for p in r["pictures"]]) for k in keys},
                   floor=dict(min=min(floor), median=float(np.median(floor)), max=max(floor),
                              spread=max(floor) - min(floor)))
    if task == "baker1":
        summary["statistics_question_pictures"] = {
            k: stats([p[k] for r in records for p in r["pictures"] if p["question"]]) for k in keys}
    if task == "aboody1":
        overlaps = [r["prize_ring_iou"] for r in records]
        summary["prize_ring_iou"] = dict(min=min(overlaps), median=float(np.median(overlaps)), max=max(overlaps))
    summary["misreads"] = {}
    for name in records[0]["misreads"]:
        results = [(r["trial"], r["misreads"][name]) for r in records]
        drawn = [(ident, m) for ident, m in results if "increase" in m]
        increases = [m["increase"] for _, m in drawn]
        summary["misreads"][name] = dict(
            trials=len(drawn), not_applicable=sum(not m["applies"] for _, m in results),
            rejected=[dict(trial=ident, reason=m["rejected"]) for ident, m in results if "rejected" in m],
            increase=dict(min=min(increases), median=float(np.median(increases)), max=max(increases)) if drawn else None,
            mean_increase=dict(min=min(m["mean_increase"] for _, m in drawn),
                               median=float(np.median([m["mean_increase"] for _, m in drawn]))) if drawn else None,
            no_increase=[ident for ident, m in drawn if m["increase"] <= 0])
    worst = sorted(rows, key=lambda row: row[0], reverse=True)[:WORST_SHOWN]
    by_id = {trial["id"]: trial for trial in trials}
    shown = []
    for value, ident, index in worst:
        trial = by_id[ident]
        scene = drawing.true_scene(task, trial)
        name = f"worst-{task}-{ident}-{index:02d}.png"
        side_by_side(task, drawing.draw(task, trial, scene)[index], drawing.real_pictures(task, trial)[index], OUT / name)
        shown.append(dict(trial=ident, picture=index, value=value, image=name))
    summary["worst"] = shown
    return summary, records


def font_record():
    """Return the Arial file the Wu drawer resolved and the Pillow and Raqm versions: the exact Wu zeros depend on them."""
    return dict(arial=wu_render._fonts(wu_render.SMALL_SIZE)[0].path, pillow=PIL.__version__,
                raqm=features.version("raqm"))


def number(value):
    return f"{value:.3g}" if value else "0"


def report(results):
    """Return the Markdown report of results."""
    tasks = results["tasks"]
    lines = ["# Drawer check: drawing each trial's true scene, and its misreads", "",
             f"Run {results['date']} by `scripts/check_drawers.py`. Every trial of each task was drawn from its true "
             "scene (`ablations_0_3/drawing.py`) and each drawing compared with the real picture.", "",
             f"Wu panel font: `{results['font']['arial']}` (Pillow {results['font']['pillow']}, Raqm "
             f"{results['font']['raqm']}); the exact Wu zeros depend on this file.", "",
             f"Wu truth: decoded with Arial; the decoded Wu 1 truth agreed with the authors' definitions in every field "
             f"of all {tasks['wu1']['frames_checked_against_authored_definitions']} frames, and every Wu 2 panel value "
             "was read (Wu 2 has no authored frames to check against).", "",
             "| task | trials | pictures | metric | mean | max | plain: mean abs RGB (mean / max) | "
             "plain: changed pixels (mean / max) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for task, summary in tasks.items():
        s = summary["statistics"]
        main = s[summary["metric"]]
        abs_rgb = f"{number(s['mean_abs_rgb']['mean'])} / {number(s['mean_abs_rgb']['max'])}" if "mean_abs_rgb" in s else "n/a"
        lines.append(f"| {task} | {summary['trials']} | {summary['pictures']} | {summary['metric']} | "
                     f"{number(main['mean'])} | {number(main['max'])} | {abs_rgb} | "
                     f"{number(s['changed_fraction']['mean'])} / {number(s['changed_fraction']['max'])} |")
    question = tasks["baker1"]["statistics_question_pictures"]["rgb_error"]
    lines += ["", "Changed pixels are a fraction of the picture's pixels; for aboody they are pixels whose class differs. "
              "rgb_error is the normalized mean squared RGB difference; class_error the disagreement on the union of drawn "
              "and observed ink.", "",
              f"- baker1: the {tasks['baker1']['trials']} question pictures alone: rgb_error mean "
              f"{number(question['mean'])}, max {number(question['max'])}."]
    for task in ("wu1", "wu2"):
        s = tasks[task]["statistics"]
        lines.append(f"- {task}: changed pixels in the grid area max {number(s['changed_pixels_grid']['max'])}; in the "
                     f"side panel max {number(s['changed_pixels_panel']['max'])}.")
    lines += ["", "## Misreads: paired increase over the true scene", "",
              "Each misread changes the true scene of every trial in one way and is drawn and compared with the same real "
              "pictures. The increase is the misread's error minus the true scene's error, on the picture where it rises "
              "most (the task's metric, per picture). The floor is the true scene's error per picture across all trials; "
              "its spread is max minus min. A misread the drawer cannot draw is counted as rejected.", "",
              "| task | floor min / median / max (spread) | misread | trials drawn | increase min / median | "
              "trials with no increase | rejected | not applicable |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for task, summary in tasks.items():
        f = summary["floor"]
        floor = f"{number(f['min'])} / {number(f['median'])} / {number(f['max'])} ({number(f['spread'])})"
        for name, m in summary["misreads"].items():
            increase = f"{number(m['increase']['min'])} / {number(m['increase']['median'])}" if m["increase"] else "n/a"
            lines.append(f"| {task} | {floor} | {name} | {m['trials']} | {increase} | {len(m['no_increase'])} | "
                         f"{len(m['rejected'])} | {m['not_applicable']} |")
    egg = tasks["aboody1"]
    spread = egg["floor"]["spread"]
    medians = [m["increase"]["median"] for m in egg["misreads"].values()]
    increases = [r["misreads"][name]["increase"] for r in results["trials_aboody1"] for name in egg["misreads"]
                 if "increase" in r["misreads"][name]]
    lowered = egg["misreads"]["prize on another egg"]["no_increase"]
    lines += ["", "## Limits of the aboody1 drawing", "",
              f"- The true scene does not redraw at zero: class_error {number(egg['floor']['min'])} to "
              f"{number(egg['floor']['max'])} across trials (spread {number(egg['floor']['spread'])}). The drawing is the "
              "scene reader's schematic: eggs as small ellipses, the prize ring, the arrow stamp.",
              f"- The misreads' median increases ({number(min(medians))} to {number(max(medians))}) are smaller than the "
              f"floor's spread across trials ({number(spread)}); {sum(i > spread for i in increases)} of the "
              f"{len(increases)} single increases exceed it (largest {number(max(increases))}). Errors can be compared "
              "only between readings of the same trial.",
              f"- The prize ring is drawn weakly: its intersection over union with the real ring is "
              f"{number(egg['prize_ring_iou']['median'])} at the median (min {number(egg['prize_ring_iou']['min'])}, "
              f"max {number(egg['prize_ring_iou']['max'])}); moving the prize to another egg did not raise the error in "
              f"{len(lowered)} trial(s): {', '.join(map(str, lowered)) or 'none'}.",
              "", "## Worst cases of the true scenes (where the error is zero, the first pictures)", ""]
    for task, summary in tasks.items():
        for case in summary["worst"]:
            lines.append(f"- {task} trial {case['trial']}, picture {case['picture']}: {summary['metric']} "
                         f"{number(case['value'])}, ![{case['image']}]({case['image']})")
    lines += ["", "## Notes", ""] + [f"- {note}" for note in results["notes"]]
    return "\n".join(lines) + "\n"


NOTES = [
    "Wu: drawn as game.py drew it, with the star and the players cut from the first frame of Wu 1 trial 1 (game.py's "
    "bitmaps are not in the published repository), and the panel in Arial placed and blended as pygame's SDL_ttf "
    "does (whole-pixel glyphs and kerning, pygame's alpha blend).",
    "Wu 2 shows whose turn it is; the Wu scene has no such field, so the drawer applies the rule every Wu 2 frame "
    "follows: \"red's turn\" in even frames, \"blue's turn\" in odd ones, none in a frame with a result.",
    "Wu, unverified: the star bitmap is pasted opaquely with its white background. Whether game.py's star covered a box "
    "or a handle drawn before it in the same cell is unknown (its goal.png is not published); this never happens in the "
    "stimuli.",
    "baker1: the scene is put in the order the stimuli were drawn in before drawing (trucks Korean, Lebanese, Mexican, "
    "the Korean truck's spot first), so a reordered scene draws the same pictures (the row \"lists reversed\" above).",
    "aboody2: the route's curve is not in the scene (hand-drawn, turned or mirrored per picture, dashes about a pixel "
    "wide), so the drawing shows the route's stop at the map: the map is class 5 when the scene's route goes to it. In "
    "the real picture the map is class 5 when scene_reading/aboody2/pixel_check.py measure says the route goes to the "
    "map, which it says whenever the picture's dash pattern is not identical to the direct-route template; it does not "
    "test that the dashes reach the map. The template is the dash pattern of trial_36_20_0X and trial_12_20_0X, chosen "
    "by their IDs as direct routes, so those two trials' real class is circular. The verdict agrees with the truth in "
    "all 18 trials, but render and compare for the route is agreement with pixel_check's fixed verdict, not a "
    "comparison of route pixels. Drawn route curves were tried first and failed (route_alternatives.py and "
    "route_alternatives.txt in this folder).",
    "aboody1 and aboody2: the drawings are the scene readers' schematic class pictures (eggs as small ellipses, the "
    "prize ring, the arrow stamp; island, beach and map cells as filled squares, the ship as a star) compared with the "
    "real picture classified by colour; the authored pictures are not redrawn, so the true scene does not reach zero "
    "there. There is no RGB drawing for these tasks.",
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("worst-*.png"):
        old.unlink()
    results = dict(date=date.today().isoformat(), font=font_record(), notes=NOTES, tasks={})
    per_trial = {}
    for task in TASKS:
        print(f"checking {task}", flush=True)
        results["tasks"][task], per_trial[task] = check(task)
        summary = results["tasks"][task]
        s = summary["statistics"][summary["metric"]]
        print(f"  {summary['pictures']} pictures, {summary['metric']} mean {s['mean']:.3g} max {s['max']:.3g}")
        for name, m in summary["misreads"].items():
            increase = f"min {m['increase']['min']:.3g} median {m['increase']['median']:.3g}" if m["increase"] else "n/a"
            print(f"  {name}: {m['trials']} drawn, increase {increase}, no increase in {len(m['no_increase'])}, "
                  f"rejected {len(m['rejected'])}")
    (OUT / "results.json").write_text(json.dumps(dict(results, trials=per_trial), indent=1) + "\n")
    (OUT / "report.md").write_text(report(dict(results, trials_aboody1=per_trial["aboody1"])))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
