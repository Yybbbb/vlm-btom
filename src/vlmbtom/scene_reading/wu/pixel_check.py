"""Decode Wu participant images for an independent check of scene readings."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from ...results import save
from ...tasks import wu

# Participant display geometry and font sizes, in pixels.
CELL_SIZE = 80
GRID_BORDER = 7
GRID_ORIGIN = 3
SIDEBAR_WIDTH = 160
CELL_INTERIOR = slice(15, 65)
LABEL_SIZE = 18
VALUE_SIZE = 28

# Match the participant display's Arial glyphs and allow small rasterization differences.
GLYPH_FONT = "Arial.ttf"
GLYPH_CANVAS_SIZE = (180, 60)
WIDTH_TOLERANCE = 4
HEIGHT_TOLERANCE = 3
GLYPH_INK = 100
MAX_GLYPH_DISTANCE = 0.55
PANEL_INK = 160
COUNTDOWN_VALUES = range(100)
# The authored display starts the countdown here before applying the action sequence.
AUTHORED_COUNTDOWN_START = 10

# Empirical RGB and area cutoffs from the Wu independent pixel checker. Areas
# count interior pixels for agents and boxes, whole-tile pixels for outlines.
RED_MIN, RED_GREEN_MAX, RED_BLUE_MAX, RED_AREA = 200, 120, 120, 150
BLUE_RED_MAX, BLUE_GREEN_MIN, BLUE_MIN, BLUE_AREA = 80, 120, 200, 300
STAR_RED_MIN, STAR_GREEN_MIN, STAR_BLUE_MAX = 180, 140, 110
BOX_MAX, BOX_AREA = 60, 1500
OUTLINE_RED_MAX, OUTLINE_GREEN_MIN, OUTLINE_BLUE_MIN, OUTLINE_AREA = 60, 110, 200, 500


@lru_cache
def _glyph(word, size):
    """Return the cropped Arial mask for word rendered at size pixels."""
    try:
        font = ImageFont.truetype(GLYPH_FONT, size)
    except OSError as exc:
        raise OSError(f"Wu panel pixel checking requires {GLYPH_FONT}; Pillow could not load the font") from exc
    image = Image.new("L", GLYPH_CANVAS_SIZE)
    ImageDraw.Draw(image).text((0, 0), word, font=font, fill=255)
    return image.crop(image.getbbox())


def _recognize(mask, words, size):
    """Return the closest accepted label in words for mask at font size, or 'unknown'."""
    ink = Image.fromarray((mask * 255).astype("uint8"))
    ink = ink.crop(ink.getbbox())
    observed = np.asarray(ink) > 0
    scores = []
    for word in words:
        glyph = _glyph(word, size)
        if (
            abs(glyph.width - ink.width) > WIDTH_TOLERANCE
            or abs(glyph.height - ink.height) > HEIGHT_TOLERANCE
        ):
            continue
        expected = np.asarray(glyph.resize(ink.size)) > GLYPH_INK
        scores.append((np.sum(observed ^ expected) / np.sum(observed | expected), word))
    distance, word = min(scores, default=(1, "unknown"))
    return word if distance < MAX_GLYPH_DISTANCE else "unknown"


def _display(sidebar):
    """Return timer, terminal result and turn text decoded from the RGB sidebar."""
    mask = np.min(sidebar, axis=2) < PANEL_INK
    rows = np.flatnonzero(mask.any(axis=1))
    fields = dict(time_left=None, result=None, other=None)
    labels = {"time left:": "time_left", "result:": "result"}
    choices = {
        "other": ["red's turn", "blue's turn"],
        "time_left": list(map(str, COUNTDOWN_VALUES)),
        "result": ["SUCCESS", "FAIL"],
    }
    field = "other"
    for line in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        if not len(line):
            continue
        ink = mask[line]
        label = _recognize(ink, labels, LABEL_SIZE)
        if label in labels:
            field = labels[label]
            continue
        turn = _recognize(ink, choices["other"], LABEL_SIZE)
        if turn != "unknown":
            fields["other"] = turn
            continue
        word = _recognize(ink, choices[field], LABEL_SIZE if field == "other" else VALUE_SIZE)
        fields[field] = int(word) if word.isdigit() else word
        field = "other"
    return fields


def _objects(tile, cell, positions):
    """Record objects found in RGB tile at cell into positions. Return None."""
    center = tile[CELL_INTERIOR, CELL_INTERIOR]
    red, green, blue = center.transpose(2, 0, 1)
    if ((red > RED_MIN) & (green < RED_GREEN_MAX) & (blue < RED_BLUE_MAX)).sum() > RED_AREA:
        positions["red"] = cell
    if ((red < BLUE_RED_MAX) & (green > BLUE_GREEN_MIN) & (blue > BLUE_MIN)).sum() > BLUE_AREA:
        positions["blue"] = cell
    red, green, blue = tile.transpose(2, 0, 1)
    if ((red > STAR_RED_MIN) & (green > STAR_GREEN_MIN) & (blue < STAR_BLUE_MAX)).any():
        positions["goal"] = cell
    if (center.max(axis=2) < BOX_MAX).sum() > BOX_AREA:
        positions["boxes"].append(cell)
        outline = (red < OUTLINE_RED_MAX) & (green > OUTLINE_GREEN_MIN) & (blue > OUTLINE_BLUE_MIN)
        if outline.sum() > OUTLINE_AREA:
            positions["held"].append(cell)


def pixels(path):
    """Return object coordinates and panel fields decoded from the participant PNG at path."""
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    sidebar = width - SIDEBAR_WIDTH
    positions = dict(red=None, blue=None, goal=None, boxes=[], held=[])
    for row in range((height - GRID_BORDER) // CELL_SIZE):
        for column in range((sidebar - GRID_BORDER) // CELL_SIZE):
            top = GRID_ORIGIN + CELL_SIZE * row
            left = GRID_ORIGIN + CELL_SIZE * column
            _objects(rgb[top : top + CELL_SIZE, left : left + CELL_SIZE], [column, row], positions)
    return {**positions, **_display(rgb[:, sidebar:])}


class _Comparisons:
    """Accumulate frame- and trial-level agreement for each source and field."""

    def __init__(self):
        """Initialize empty field results and disagreement records."""
        self.fields = defaultdict(list)
        self.disagreements = []

    def record(self, source, trial, filename, observed, expected):
        """Compare expected fields with observed for source, trial and filename. Return None."""
        for field, reference in expected.items():
            reading = observed.get(field)
            if field in ("boxes", "held", "walls"):
                reading = sorted(reading) if reading is not None else None
                reference = sorted(reference) if reference is not None else None
            self.fields[source + "/" + field].append((trial, reading == reference))
            if reading != reference:
                self.disagreements.append(
                    dict(
                        source=source,
                        trial=trial,
                        frame=filename,
                        field=field,
                        reader=reading,
                        check=reference,
                    )
                )

    def report(self):
        """Return per-field counts and all individual disagreement records."""
        totals = {}
        for field, observations in self.fields.items():
            trials = {trial for trial, _ in observations}
            failures = {trial for trial, agrees in observations if not agrees}
            totals[field] = dict(
                frames=len(observations),
                agree=sum(agrees for _, agrees in observations),
                trials=len(trials),
                all_agree=len(trials - failures),
            )
        return dict(counts=totals, disagreements=self.disagreements)


def _move(cell, delta):
    """Return cell translated by the column and row displacement delta."""
    return [cell[0] + delta[0], cell[1] + delta[1]]


def _authored_display(definition, geometry):
    """Yield experiment-one display states from the authored action definition and grid geometry."""
    red = definition["red_start"]
    blue = definition["blue_start"]
    boxes = geometry["box_starts"]
    held = set()
    duration = AUTHORED_COUNTDOWN_START
    for turn in range(duration + 1):
        state = dict(
            red=red,
            blue=blue,
            boxes=boxes,
            goal=geometry["goal"],
            other=None,
            held=[box for index, box in enumerate(boxes) if index in held],
            time_left=duration - turn,
            result=None,
        )
        yield state
        if red == geometry["goal"] or turn == duration:
            yield dict(state, result="SUCCESS" if red == geometry["goal"] else "FAIL")
            return
        if turn < len(definition["blue_path"]):
            delta = definition["blue_path"][turn]
            blue = _move(blue, delta)
            boxes = [_move(box, delta) if index in held else box for index, box in enumerate(boxes)]
        if turn < len(definition["red_path"]):
            red = _move(red, definition["red_path"][turn])
        changes = definition["box_changes"].get(str(turn + 1), [])
        held.symmetric_difference_update(index for index, box in enumerate(boxes) if box in changes)


def _check_trial(checks, authored_checks, experiment, trial, episode, definition):
    """Accumulate checks and authored_checks for trial and episode using the authored experiment and definition.
    Return None. Experiment one supplies full actions and experiment two supplies starts.
    """
    number = trial["num"]
    geometry = wu.authored_grid(experiment, number)
    scene = episode["scene"] or {}
    paths = trial["frames"]
    authored = list(_authored_display(definition, geometry)) if experiment == 1 else None
    if authored is not None and len(authored) != len(paths):
        raise ValueError(
            f"trial {number}: authored display length disagrees with participant images"
        )
    for index, path in enumerate(paths):
        positions = scene["frames"][index] if scene else {}
        display = episode["frames"][index]
        reading = {**positions, **display, "goal": scene.get("goal")}
        decoded = pixels(path)
        if authored is not None:
            authored_checks.record("authored", number, path.name, decoded, authored[index])
            checks.record("pixels", number, path.name, reading, decoded)
            continue
        expected = {key: geometry[key] for key in ("grid", "goal", "walls")}
        if index == 0:
            expected["boxes"] = geometry["box_starts"]
            for player in ("red", "blue"):
                if player + "_start" in definition:
                    expected[player] = definition[player + "_start"]
        checks.record("definitions", number, path.name, {**scene, **positions}, expected)
        checks.record("pixels", number, path.name, reading, decoded)


def compare(experiment, out, trials, episodes, definitions):
    """Check trials and episodes against pixels and authored definitions for experiment.
    Write pixel_check.json under out plus authored_pixel_check.json for experiment one. Return None.
    """
    by_number = {definition["num"]: definition for definition in definitions}
    checks = _Comparisons()
    authored_checks = _Comparisons()
    for trial in trials:
        number = trial["num"]
        _check_trial(
            checks, authored_checks, experiment, trial, episodes[str(number)], by_number[number]
        )
    save(out / "pixel_check.json", checks.report())
    if experiment == 1:
        save(out / "authored_pixel_check.json", authored_checks.report())
