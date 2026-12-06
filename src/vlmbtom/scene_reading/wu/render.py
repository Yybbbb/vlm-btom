"""Draw the Wu participant frames from a Wu scene, for render and compare.

The drawing follows the code that drew the stimuli, model/game.py in Wu et al.'s repository: 80-pixel cells with
light grey edges; 7-pixel black walls along the top, right and bottom of the grid and between cells (no wall on the
left); 60-pixel black boxes, a held box with a 10-pixel blue rounded outline and a blue handle to the blue player; the
star; the two players as circles with eyes, drawn last; and a 160-pixel side panel. Objects are drawn in the order
game.py reads them from the grid file (row by row, left to right, a wall below a cell before what stands on it).

Two parts of the drawing are not in game.py and come from the stimuli themselves:
- The bitmaps game.py loads for the star and the eyes (graphics/goal.png and graphics/eye.png) are not in the published
  repository. The star and the two players (circle, ring and eyes; the eyes only ever lie on a player) are cut from
  the first frame of Wu 1 trial 1 and pasted, a player through the disc that pygame fills for a circle of radius 25.
- The panel positions were measured in the stimuli; they follow game.py except that Wu 1 puts "result:" higher, at
  half the height plus 30 pixels, and only Wu 2 shows whose turn it is: "red's turn" in even frames and "blue's turn"
  in odd ones, and no turn line in a frame that shows a result (every one of the 495 Wu 2 frames follows this rule).

The panel text is drawn in Arial, as game.py's pygame.font.SysFont('Arial'), with the font file the Wu decoder reads the
panel with (tasks/wu_frames.py GLYPH_FONT), placed and blended as pygame's SDL_ttf does (see _text); a missing Arial,
or a Pillow without Raqm layout, raises OSError.
"""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from ...tasks import wu
from ...tasks.wu_frames import GLYPH_FONT, as_cell

CELL = 80
WALL_WIDTH = 7
MARGIN = WALL_WIDTH // 2
SIDEBAR_WIDTH = 2 * CELL
BOX_WIDTH = CELL * 3 // 4
HANDLE_WIDTH = 10
HANDLE_RADIUS = HANDLE_WIDTH // 3
STAR_WIDTH = 60
AGENT_RADIUS = 25

WHITE = (255, 255, 255)
LINE = (200, 200, 200)
BLACK = (0, 0, 0)
COLOURS = {"red": (255, 60, 60), "blue": (0, 170, 255)}

# Panel text: pygame's Arial at 18 and 28 pixels. A text surface of pygame is as wide as the text's advance and
# SMALL_HEIGHT tall for the small font; its baseline lies ASCENT below its top. Measured against the stimuli with Arial
# (the values that redraw them, SDL_ttf's ascent and height for Arial at these sizes).
SMALL_SIZE, LARGE_SIZE = 18, 28
ASCENT = {SMALL_SIZE: 17, LARGE_SIZE: 26}
SMALL_HEIGHT = 21
TEXT_SPACING = 10

# The frame the star and player bitmaps are cut from, and where they stand in it.
SPRITE_FRAME = "docs/experiment1/intention/trials/1/00.png"
SPRITE_CELLS = {"star": (5, 2), "red": (0, 0), "blue": (0, 3)}


def _top_left(cell):
    """Return the pixel of the top-left corner of cell, as game.py's top_left."""
    return CELL * cell[0] + MARGIN, CELL * cell[1] + MARGIN


def _center(cell):
    """Return the centre pixel of cell, as game.py's center."""
    left, top = _top_left(cell)
    return left + CELL // 2, top + CELL // 2


def _disc(radius):
    """Return the boolean (2 radius) square mask of the disc that pygame 2's draw.circle fills, centred at radius."""
    mask = np.zeros((2 * radius, 2 * radius), dtype=bool)
    f, dx, dy, x, y = 1 - radius, 0, -2 * radius, 0, radius

    def row(left, top, right):
        mask[top + radius, left + radius:right + radius + 1] = True

    while x < y:
        if f >= 0:
            y -= 1
            dy += 2
            f += dy
        x += 1
        dx += 2
        f += dx + 1
        if f >= 0:
            row(-x, y - 1, x - 1)
            row(-x, -y, x - 1)
        row(-y, x - 1, y - 1)
        row(-y, -x, y - 1)
    return mask


@lru_cache
def _sprites():
    """Return the star bitmap and each player's bitmap with its paste mask, cut from SPRITE_FRAME.

    Raise ValueError when the cut regions do not hold the star and the two players."""
    path = wu.repo_dir() / SPRITE_FRAME
    with Image.open(path) as image:
        frame = image.convert("RGB")
    left, top = _top_left(SPRITE_CELLS["star"])
    offset = (CELL - STAR_WIDTH) // 2
    star = frame.crop((left + offset, top + offset, left + offset + STAR_WIDTH, top + offset + STAR_WIDTH))
    pixels = np.asarray(star).astype(int)
    if not ((pixels[..., 0] > 200) & (pixels[..., 1] > 150) & (pixels[..., 2] < 50)).any():
        raise ValueError(f"no star at {SPRITE_CELLS['star']} in {path}")
    disc = Image.fromarray(_disc(AGENT_RADIUS))
    players = {}
    for name in ("red", "blue"):
        x, y = _center(SPRITE_CELLS[name])
        bitmap = frame.crop((x - AGENT_RADIUS, y - AGENT_RADIUS, x + AGENT_RADIUS, y + AGENT_RADIUS))
        colour = np.all(np.asarray(bitmap) == COLOURS[name], axis=2)
        if colour.sum() < np.pi * (AGENT_RADIUS - 2) ** 2 / 2 or (colour & ~_disc(AGENT_RADIUS)).any():
            raise ValueError(f"no {name} player at {SPRITE_CELLS[name]} in {path}")
        players[name] = bitmap, disc
    return star, players


@lru_cache
def _fonts(size):
    """Return Arial (GLYPH_FONT) at size pixels twice: laid out glyph by glyph (hinted whole-pixel advances) and shaped
    (to read the font's kerning). Raise OSError naming the font when Pillow cannot load it, and OSError when Pillow has
    no Raqm layout (it would lay the text out without kerning, with only a warning)."""
    if not features.check("raqm"):
        raise OSError("the Wu drawer needs Pillow's Raqm text layout (libraqm) to read Arial's kerning")
    try:
        return (ImageFont.truetype(GLYPH_FONT, size, layout_engine=ImageFont.Layout.BASIC),
                ImageFont.truetype(GLYPH_FONT, size, layout_engine=ImageFont.Layout.RAQM))
    except OSError as error:
        raise OSError(f"the Wu drawer needs {GLYPH_FONT}; Pillow could not load the font") from error


def _objects(scene):
    """Return the walls, boxes and star of scene in game.py's drawing order, as (kind, value) pairs.

    game.py draws the objects in the order it reads the grid file: row by row, a wall on the left edge of a cell
    (character 2x - 1) before the cell's own character (2x), where a wall below the cell comes before a box or the
    star. A box keeps the place of its starting cell."""
    keyed = []
    for pair in scene["walls"]:
        first, second = sorted(as_cell(cell) for cell in pair)
        if first[1] == second[1] and second[0] == first[0] + 1:
            keyed.append(((second[1], 2 * second[0] - 1, 0), ("left_wall", second)))
        elif first[0] == second[0] and second[1] == first[1] + 1:
            keyed.append(((first[1], 2 * first[0], 0), ("bottom_wall", first)))
        else:
            raise ValueError(f"a wall joins cells that are not neighbours: {pair}")
    goal = as_cell(scene["goal"])
    keyed.append(((goal[1], 2 * goal[0], 1), ("star", goal)))
    for index, track in enumerate(scene["box_tracks"]):
        start = as_cell(track[0])
        keyed.append(((start[1], 2 * start[0], 1), ("box", index)))
    return [item for _, item in sorted(keyed, key=lambda pair: pair[0])]


def _check(scene):
    """Raise ValueError when scene cannot be drawn: grid size, cells (wall cells included) outside the grid, tracks
    of the wrong length, a held cell without a box, or a missing time."""
    width, height = scene["grid"]["width"], scene["grid"]["height"]
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ValueError(f"the grid must have a positive integer width and height: {scene['grid']}")
    frames = len(scene["frames"])
    if not frames or len(scene["display"]) != frames or any(len(track) != frames for track in scene["box_tracks"]):
        raise ValueError("frames, display and every box track must have one entry per frame")
    cells = [scene["goal"], *(f[player] for f in scene["frames"] for player in ("red", "blue")),
             *(cell for track in scene["box_tracks"] for cell in track),
             *(cell for d in scene["display"] for cell in d["held"]), *(cell for pair in scene["walls"] for cell in pair)]
    for cell in cells:
        x, y = as_cell(cell)
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"cell {cell} lies outside the {width} by {height} grid")
    for index, d in enumerate(scene["display"]):
        boxes = {as_cell(track[index]) for track in scene["box_tracks"]}
        if not {as_cell(cell) for cell in d["held"]} <= boxes:
            raise ValueError(f"a held box is not a box in frame {index}")
        if type(d["time_left"]) is not int or d["time_left"] < 0:
            raise ValueError(f"time left must be a nonnegative integer in frame {index}: {d['time_left']!r}")
        if d["result"] is not None and not isinstance(d["result"], str):
            raise ValueError(f"the result must be text or None in frame {index}: {d['result']!r}")


def _wall(draw, start, end):
    """Draw a 7-pixel wall from start to end as pygame's draw.line: centred on the line, ends flat."""
    (x0, y0), (x1, y1) = start, end
    half = WALL_WIDTH // 2
    if x0 == x1:
        draw.rectangle((x0 - half, min(y0, y1), x0 + half, max(y0, y1)), fill=BLACK)
    else:
        draw.rectangle((min(x0, x1), y0 - half, max(x0, x1), y0 + half), fill=BLACK)


def _handle(draw, start, end):
    """Draw the 10-pixel blue handle from start to end as pygame's draw.line with an even width: a span across the
    line at each step along it, the extra pixel below or to the right. Exact for a horizontal or vertical handle (a
    held box beside the player, as in every stimulus); other directions are an approximation."""
    (x0, y0), (x1, y1) = start, end
    half = HANDLE_WIDTH // 2
    if abs(x1 - x0) <= abs(y1 - y0):
        for t in range(abs(y1 - y0) + 1):
            y = y0 + t * (1 if y1 >= y0 else -1)
            x = round(x0 + (x1 - x0) * t / max(abs(y1 - y0), 1))
            draw.line((x - half + 1, y, x + half, y), fill=COLOURS["blue"])
    else:
        for t in range(abs(x1 - x0) + 1):
            x = x0 + t * (1 if x1 >= x0 else -1)
            y = round(y0 + (y1 - y0) * t / max(abs(x1 - x0), 1))
            draw.line((x, y - half + 1, x, y + half), fill=COLOURS["blue"])


def _text(image, panel_left, top, text, size, colour=BLACK):
    """Draw text centred in the panel as pygame draws it with SDL_ttf: each glyph at a whole pixel (hinted advances
    plus the font's kerning rounded to whole pixels), the text surface's top at top, and the anti-aliased glyphs
    blended onto the picture as pygame blends an alpha surface: d + (((s - d) a + s) >> 8)."""
    glyphs, shaped = _fonts(size)
    advances = [glyphs.getlength(char) for char in text]
    kerning = [0] + [round(shaped.getlength(a + b) - shaped.getlength(a) - shaped.getlength(b))
                     for a, b in zip(text, text[1:])]
    width = int(sum(advances) + sum(kerning))
    x = panel_left + (SIDEBAR_WIDTH - width) // 2
    coverage = Image.new("L", image.size, 0)
    pen = ImageDraw.Draw(coverage)
    for char, advance, kern in zip(text, advances, kerning):
        x += kern
        pen.text((x, top + ASCENT[size]), char, font=glyphs, fill=255, anchor="ls")
        x += advance
    box = coverage.getbbox()
    if box is None:
        return
    left, upper, right, lower = box
    alpha = np.asarray(coverage, dtype=np.int32)[upper:lower, left:right, None]
    under = np.asarray(image, dtype=np.int32)[upper:lower, left:right]
    source = np.array(colour, dtype=np.int32)
    blended = under + (((source - under) * alpha + source) >> 8)
    image.paste(Image.fromarray(blended.astype(np.uint8)), (left, upper))


def _frame(scene, index, experiment, objects, star, players):
    """Return the RGB picture of frame index of scene."""
    width, height = scene["grid"]["width"], scene["grid"]["height"]
    grid_width, grid_height = CELL * width + WALL_WIDTH, CELL * height + WALL_WIDTH
    image = Image.new("RGB", (grid_width + SIDEBAR_WIDTH, grid_height), WHITE)
    draw = ImageDraw.Draw(image)
    for x in range(width):
        for y in range(height):
            left, top = _top_left((x, y))
            draw.rectangle((left, top, left + CELL - 1, top + CELL - 1), outline=LINE)
    frame, display = scene["frames"][index], scene["display"][index]
    held = {as_cell(cell) for cell in display["held"]}
    for kind, value in objects:
        if kind == "box":
            cell = as_cell(scene["box_tracks"][value][index])
            left, top = _top_left(cell)
            if cell in held:
                _handle(draw, _center(cell), _center(as_cell(frame["blue"])))
                offset = (CELL - BOX_WIDTH - HANDLE_WIDTH) // 2
                draw.rounded_rectangle((left + offset, top + offset, left + CELL - offset - 1, top + CELL - offset - 1),
                                       radius=HANDLE_RADIUS, outline=COLOURS["blue"], width=HANDLE_WIDTH)
            offset = (CELL - BOX_WIDTH) // 2
            draw.rectangle((left + offset, top + offset, left + offset + BOX_WIDTH - 1, top + offset + BOX_WIDTH - 1),
                           fill=BLACK)
        elif kind == "star":
            left, top = _top_left(value)
            offset = (CELL - STAR_WIDTH) // 2
            image.paste(star, (left + offset, top + offset))
        elif kind == "left_wall":
            left, top = _top_left(value)
            _wall(draw, (left, top), (left, top + CELL))
        else:
            left, top = _top_left(value)
            _wall(draw, (left, top + CELL), (left + CELL, top + CELL))
    _wall(draw, _top_left((0, 0)), _top_left((width, 0)))
    _wall(draw, _top_left((width, 0)), _top_left((width, height)))
    _wall(draw, _top_left((0, height)), _top_left((width, height)))
    for name in ("red", "blue"):
        bitmap, mask = players[name]
        x, y = _center(as_cell(frame[name]))
        image.paste(bitmap, (x - AGENT_RADIUS, y - AGENT_RADIUS), mask)
    _text(image, grid_width, 4 * TEXT_SPACING, "time left:", SMALL_SIZE)
    _text(image, grid_width, 5 * TEXT_SPACING + SMALL_HEIGHT, str(display["time_left"]), LARGE_SIZE)
    if experiment == 2 and display["result"] is None:
        turn = "red" if index % 2 == 0 else "blue"
        top = grid_height // 2 - (4 * TEXT_SPACING if height > 4 else 0)
        _text(image, grid_width, top, f"{turn}'s turn", SMALL_SIZE, COLOURS[turn])
    top = grid_height // 2 + 3 * TEXT_SPACING if experiment == 1 else grid_height * 2 // 3
    _text(image, grid_width, top, "result:", SMALL_SIZE)
    if display["result"]:
        _text(image, grid_width, top + TEXT_SPACING + SMALL_HEIGHT, display["result"].upper(), LARGE_SIZE)
    return image


def draw(scene, experiment):
    """Return one RGB picture per frame of the Wu scene, for Wu experiment 1 or 2, in frame order.

    scene has the layout of a Wu scene (scene_reading.rules.check_wu_scene): grid, walls, goal, frames (red and blue
    cells), box_tracks and display (held, time_left, result). Raise ValueError for a scene that cannot be drawn and
    KeyError for a missing field."""
    if experiment not in (1, 2):
        raise ValueError(f"unknown Wu experiment {experiment!r}")
    _check(scene)
    objects = _objects(scene)
    star, players = _sprites()
    return [_frame(scene, index, experiment, objects, star, players) for index in range(len(scene["frames"]))]
