"""Decode the Wu participant frames: object cells and panel fields from the pixels, and box tracks and
player paths across frames. The loader's reference scene and the fixed Wu reader's checks use them."""

from functools import lru_cache

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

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


def _box_tracks(frames):
    """Return one track per box across frames, matching displaced boxes nearest first."""
    tracks = [[box] for box in frames[0]["boxes"]]
    for positions in frames[1:]:
        occupied = set(positions["boxes"])
        if len(occupied) != len(tracks):
            raise ValueError("the number of boxes changes between frames")
        moved = [track for track in tracks if track[-1] not in occupied]
        unmatched = sorted(occupied - {track[-1] for track in tracks})
        for track in tracks:
            if track[-1] in occupied:
                track.append(track[-1])
        for track in moved:
            nearest = min(
                unmatched,
                key=lambda cell: abs(cell[0] - track[-1][0]) + abs(cell[1] - track[-1][1]),
            )
            unmatched.remove(nearest)
            track.append(nearest)

    return tracks


def with_paths(scene: dict) -> dict:
    """Return scene augmented with box tracks, endpoints and player paths.

    Boxes are followed from frame to frame: a box whose cell is still occupied
    stayed; the others are matched to the newly occupied cells, nearest first.
    Raises ValueError if the frames are malformed or the number of boxes changes.
    """
    try:
        frames = [
            {
                "red": as_cell(positions["red"]),
                "blue": as_cell(positions["blue"]),
                "boxes": sorted({as_cell(box) for box in positions["boxes"]}),
            }
            for positions in scene["frames"]
        ]
    except (KeyError, TypeError) as error:
        raise ValueError(f"malformed frames: {error}") from error
    if not frames:
        raise ValueError("no frames")
    tracks = _box_tracks(frames)

    def path(player):
        """Return consecutive distinct positions for the given player."""
        cells = [list(frames[0][player])]
        for positions in frames[1:]:
            if list(positions[player]) != cells[-1]:
                cells.append(list(positions[player]))
        return cells

    return {
        **scene,
        "boxes": [{"start": list(track[0]), "end": list(track[-1])} for track in tracks],
        "box_tracks": [[list(cell) for cell in track] for track in tracks],
        "red_path": path("red"),
        "blue_path": path("blue"),
    }


def as_cell(cell):
    """Return cell as an integer coordinate pair or raise ValueError."""
    if not (
        isinstance(cell, (list, tuple))
        and len(cell) == 2
        and all(isinstance(value, int) for value in cell)
    ):
        raise ValueError(f"not a cell: {cell!r}")
    return (cell[0], cell[1])
