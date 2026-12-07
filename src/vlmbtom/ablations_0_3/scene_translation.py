"""Scene translation (component 3, render and compare): one reading turned into its task's scene by a text-only VLM
request that sees no picture and no truth.

The translator writes the task's layout (LAYOUTS). For baker1, aboody1 and aboody2 that is drawing.true_scene's
layout; for wu1 and wu2 it leaves out what code derives from the frames (derived: the box tracks, each box's start and
end and the two players' paths by tasks/wu_frames.with_paths, and each display entry's boxes copied from its frame),
so the saved scene still has true_scene's layout and drawing.draw works on it.

The request (translation_prompt) holds, in order: the trial's instruction text without its pictures (as the checks
receive it); the number of pictures and their size in pixels read from the files (proposer.picture_size, the sentence
component 0's proposal states); the reading text exactly as components 4-8 receive it; the format's definitions
(objects, coordinate frame, entries) only when the text does not already carry them (definitions_carried; a reading
written by run_task always does); the task's fixed layout description (layout_description: the fields and their
meanings, the cell coordinate convention and how cells sit in the picture, from the drawer and stimulus code); for
aboody1 and aboody2, whose grids move by a pixel or so from trial to trial, the grid measured in the trial's picture
by the scene reader's own code (grid_geometry: the grid lines and their spacing, never an object); in the grouped
mode, which part is asked and the parts translated before it; then the task (TRANSLATION_TASK). Thinking follows the
global switch: enable_thinking is not set, and with the switch on the client sends its default budget
(DEFAULT_THINKING_BUDGET).

The reply is {"scene": <the scene>, "tags": {<path or path prefix>: "stated" | "filled_in" | "blank"}}: a path's tag
covers every leaf under it and a longer path overrides a shorter one. Its structure is checked by code
(structure_faults): JSON, not cut off at max_tokens, exactly the layout's keys, each value of the right type (a pair is
two integers; ints, bools, enum strings; null anywhere), the lengths the layout fixes (one entry per picture where it
has one), every leaf tagged and "blank" exactly for the nulls the layout gives no meaning, and for Wu frames from which
with_paths can derive the box tracks. All faults are sent back together once for correction (the prompt again with the
faults, as comparison.series and thinking_json do). The task's rules (scene_reading/rules.py) are not applied: a
translated scene may break them, which render and compare sees when draw raises.

Two modes (MODES): one_request asks the whole scene at once; grouped asks the parts of GROUPS in order, each request
seeing the parts translated before it, and merges them (merged). A grouped translation stops at the first part that
still fails after its correction.

One record per reading: dict(scene=<the full scene; a blank value is None>, tags={leaf path: tag} for every leaf the
translator wrote (the leaves of written(scene); derived leaves have no tag), faults=[the structure faults left after
the correction], mode=<the mode>); translate_trials adds text_sha256, the SHA-256 of the reading's text
(text_hash), so that render and compare can tell translations of other readings. A reply that still fails gives
scene=None (tags {}) with its faults; it is never replaced by a default. A grouped record that stopped also has parts,
the valid parts translated before the failing one ({part: {"scene", "tags"}}), for diagnosis only. leaves(scene)
defines the leaves and their paths.

Each request is asked at the position stage="scene_translation" with the task, trial, format, the reading's index in
run_task, the group (grouped mode only) and the attempt, counted from 1.
"""
import hashlib
import json
from statistics import mean
from typing import NamedTuple

from PIL import Image

from vlmbtom.commands.infer_mental_states import CANDIDATE_ORDER
from vlmbtom.commands.run_task import TASKS, instruction_header
from vlmbtom.config import ROOT
from vlmbtom.readouts import forced_choice
from vlmbtom.readouts.bayesian import _unique_object
from vlmbtom.readouts.inputs import stimulus
from vlmbtom.representation.format_choice.proposer import picture_size
from vlmbtom.results import load_representations
from vlmbtom.scene_reading.aboody1.grid import BOTTOM_Y, locate
from vlmbtom.scene_reading.aboody1.scene import SIDES
from vlmbtom.scene_reading.aboody2.grid import boundaries
from vlmbtom.scene_reading.wu.render import CELL, MARGIN, SIDEBAR_WIDTH, WALL_WIDTH
from vlmbtom.tasks.aboody import CELL_PITCH, ENTRANCE, FIELD_HEIGHT, FIELD_WIDTH, LEFT_INNER_X, RIGHT_INNER_X
from vlmbtom.tasks.baker import CUISINES, PARKING_SPOTS
from vlmbtom.tasks.baker_pictures import PANEL_HEIGHT, SCALE
from vlmbtom.tasks.wu_frames import with_paths
from vlmbtom.vlm.client import MAX_OUTPUT_TOKENS, TransportFailure, join, message_content, ordered_map

from .picture_agreement import format_context

STAGE = "scene_translation"
MODES = ("one_request", "grouped")
TAGS = ("stated", "filled_in", "blank")
WU_TASKS = ("wu1", "wu2")
# The first request and one correction.
TRANSLATION_ATTEMPTS = 2
# Reply room after thinking: the service's maximum.
SCENE_TRANSLATION_TOKENS = MAX_OUTPUT_TOKENS
# Faults shown in a correction request; the record keeps them all.
FAULTS_SHOWN = 20
# The tasks whose grid moves by a pixel or so from trial to trial: their request carries the grid measured in the
# trial's picture (grid_geometry).
MEASURED = ("aboody1", "aboody2")
# A list's length that is one entry per picture of the trial.
PICTURES = "pictures"


class Layout(NamedTuple):
    """One field of a scene layout: its kind ("pair", "int", "bool", "enum", "dict" or "list") and what that kind
    needs."""

    kind: str
    choices: tuple = ()      # enum: the allowed strings
    fields: tuple = ()       # dict: (name, Layout) pairs in the layout's order
    item: object = None      # list: the Layout of every item
    length: object = None    # list: None (any length), a number, or PICTURES
    unordered: bool = False  # list: its order means nothing (the grader matches its items by cost)
    nullable: bool = False   # null is a value here (no result shown, a truck not on the campus), not a blank


PAIR = Layout("pair")
INT = Layout("int")
BOOL = Layout("bool")


def enum(*choices, nullable=False):
    return Layout("enum", choices=choices, nullable=nullable)


def obj(**fields):
    return Layout("dict", fields=tuple(fields.items()))


def listof(item, length=None, unordered=False):
    return Layout("list", item=item, length=length, unordered=unordered)


# The Wu fields the translator writes; derived adds the rest of true_scene's layout.
_WU = obj(grid=obj(width=INT, height=INT),
          walls=listof(listof(PAIR, length=2, unordered=True), unordered=True),
          goal=PAIR,
          frames=listof(obj(red=PAIR, blue=PAIR, boxes=listof(PAIR, unordered=True)), length=PICTURES),
          display=listof(obj(time_left=INT, result=enum("SUCCESS", "FAIL", nullable=True),
                             held=listof(PAIR, unordered=True)), length=PICTURES))
_EGG_FIELD = obj(entrance=listof(INT, length=len(ENTRANCE)), eggs=listof(listof(INT, length=3), unordered=True),
                 prize_node=INT)
# The layout the translator writes for each task: drawing.true_scene's keys, types and fixed lengths, in its key order,
# except the Wu fields derived from the frames.
LAYOUTS = {
    "wu1": _WU,
    "wu2": _WU,
    "baker1": obj(size=PAIR, buildings=listof(obj(origin=PAIR, size=PAIR), unordered=True),
                  parking_spots=listof(PAIR, length=PARKING_SPOTS, unordered=True),
                  trucks=listof(obj(cuisine=enum(*CUISINES), cell=Layout("pair", nullable=True)),
                                length=len(CUISINES), unordered=True),
                  path=listof(PAIR, length=PICTURES), eating=BOOL),
    "aboody1": obj(choice=enum(*SIDES), left=_EGG_FIELD, right=_EGG_FIELD),
    "aboody2": obj(width=INT, height=INT, land=listof(PAIR, unordered=True), beach=PAIR, ship=PAIR, map=PAIR,
                   fetched_map=BOOL),
}
# The parts of the grouped mode, in the order they are asked, and the layout's fields each holds: a key, or
# "key/*/field" for one field of every entry of a list of objects. Every field of the layout is in exactly one part.
# The grader also counts its outcomes by these parts.
_WU_GROUPS = (("layout", ("grid", "walls", "goal")),
              ("agents_and_boxes", ("frames", "display/*/held")),
              ("panel", ("display/*/time_left", "display/*/result")))
GROUPS = {
    "wu1": _WU_GROUPS,
    "wu2": _WU_GROUPS,
    "baker1": (("layout", ("size", "buildings", "parking_spots", "trucks")), ("path_and_eating", ("path", "eating"))),
    "aboody1": (("layout", ("left", "right")), ("choice_and_route", ("choice",))),
    "aboody2": (("layout", ("width", "height", "land", "beach", "ship", "map")),
                ("choice_and_route", ("fetched_map",))),
}

_WU_DESCRIPTION = f"""A Wu scene: a grid of cells with walls, the star (the goal), black boxes and the two players, \
red and blue, in every picture, and what the side panel shows.

Cells: cell [x, y] is column x, from 0 at the left, and row y, from 0 at the top. Cells are {CELL} pixels square: cell \
[x, y] covers pixels {CELL}x + {MARGIN} to {CELL}x + {CELL + MARGIN - 1} across and {CELL}y + {MARGIN} to \
{CELL}y + {CELL + MARGIN - 1} down from the picture's top-left corner, and its centre is pixel \
({CELL}x + {MARGIN + CELL // 2}, {CELL}y + {MARGIN + CELL // 2}). A picture is {CELL} * width + {WALL_WIDTH} + \
{SIDEBAR_WIDTH} pixels wide and {CELL} * height + {WALL_WIDTH} pixels tall: the grid, with \
{WALL_WIDTH}-pixel walls along its top, right and bottom edges, then a {SIDEBAR_WIDTH}-pixel side panel on the right \
showing "time left:" with a number and "result:" with the result once there is one. (The Wu 2 panel also says whose \
turn it is; the scene does not record it.)

Fields:
- grid: width and height, the numbers of columns and rows.
- walls: every wall inside the grid, each written as the two neighbouring cells it separates, [[x, y], [x, y]]; the \
grid's outer edges are not listed.
- goal: the star's cell.
- frames: one entry per picture, in order: the red player's cell, the blue player's cell, and the cells of all the \
boxes in that picture.
- display: one entry per picture, in order: time_left, the number under "time left:"; result, "SUCCESS" or "FAIL" when \
shown under "result:", null while no result is shown; held, the cell of the box the blue player is holding (drawn \
with a blue outline and a blue handle to the blue player) as a one-cell list, or [] when none.
Null is a value only in a display result, where it means no result is shown; anywhere else null means blank."""

_BAKER_DESCRIPTION = f"""A food-truck campus scene: the campus map with its buildings and parking spots, the food \
trucks, the student's cell in every picture, and whether he is eating at the end.

Cells: cell [x, y] is column x, from 1 at the left to width, and row y, from 1 at the bottom to height. Cells are \
{SCALE} pixels square, and the centre of cell [x, y] is pixel ({SCALE}x, {SCALE}(height + 1 - y)) from the picture's \
top-left corner. A picture is {SCALE}(width + 1) pixels wide and {SCALE}(height + 1) + {PANEL_HEIGHT} pixels tall: \
the map, {SCALE}(height + 1) pixels tall, a white campus inside a black border half a cell wide, then a \
{PANEL_HEIGHT}-pixel strip below it saying "Play: click to see next step", or "Pause" in the last picture.

Fields:
- size: [width, height], the campus's numbers of columns and rows.
- buildings: every building (a solid black rectangle) as its bottom-left cell (origin, [x, y]) and its width and \
height in cells (size, [w, h]). A building the reading gives by corners or an extent in pixels or fractions is \
converted as one region, not corner by corner: it holds each cell whose centre lies inside that rectangle (across a \
side too thin to hold a centre, the cells its middle line runs through). A building whose ends the reading does not \
give covers no cell of the student's path: it stops one cell short of where the path crosses its rows.
- parking_spots: the cells of the {PARKING_SPOTS} parking spots (yellow squares).
- trucks: one entry for each cuisine, {", ".join(CUISINES[:-1])} and {CUISINES[-1]} (the trucks marked \
{", ".join(c[0] for c in CUISINES[:-1])} and {CUISINES[-1][0]}): its cell, a parking spot, or null when that truck is \
not on the campus.
- path: the student's cell in every picture, one per picture, in order (he may stay in a cell); the question picture \
is not one of the pictures. From one picture to the next he stays or moves to a cell that shares an edge with his \
cell, never into a building. His positions are converted as one walk, not position by position: each goes to the cell \
it lies in, a position on the edge between two cells to the one that keeps every move a single step, and a route the \
reading gives as moves or turning points is walked one cell per picture, staying at its end.
- eating: whether the student is drawn eating (puffed cheeks) in the last picture.
Null is a value only in a truck's cell, where it means the truck is not on the campus; anywhere else null means \
blank."""

_EGG_DESCRIPTION = f"""An egg-hunt scene: two fields, left and right, each with its eggs and the prize egg circled, \
and the arrow showing which field Sarah chose.

Positions: eggs lie on the crossings of a field's grid lines, not in cells. Each field has {FIELD_WIDTH} vertical \
lines, x = 0 to {FIELD_WIDTH - 1}, and {FIELD_HEIGHT} horizontal lines, y = 0 to {FIELD_HEIGHT - 1}; [x, y] is the \
crossing of vertical line x and horizontal line y. x = 0 is the field's inner edge, the one nearer the middle of the \
picture, and x grows outward: to the left in the left field, to the right in the right field. y = 0 is the bottom line \
and y grows upward. The lines are about {CELL_PITCH} pixels apart; in the picture the left field's inner edge is near \
pixel column {LEFT_INNER_X}, the right field's near pixel column {RIGHT_INNER_X}, and the bottom lines near pixel row \
{BOTTOM_Y}; the arrow is below, between the fields. The entrance is the crossing [{ENTRANCE[1]}, {ENTRANCE[2]}], the \
field's inner bottom corner. (The lines measured in this trial's picture are given below.)

Fields:
- choice: "left" or "right", the field the arrow points to.
- left, right: each field's entrance, always {list(ENTRANCE)} (node {ENTRANCE[0]} at x {ENTRANCE[1]}, y \
{ENTRANCE[2]}); its eggs, each written [node, x, y], where node is a whole number from {ENTRANCE[0] + 1} up naming \
the egg, different for each egg of the field; and prize_node, the node of the egg circled as the prize.
Null always means blank in this layout."""

_PIRATE_DESCRIPTION = """A pirate scene: a square sea grid with an island (brown land cells and one light beach cell), \
the pirate ship, the map and the pirates' route.

Cells: cell [x, y] is column x, from 0 at the left, and row y, from 0 at the top, of the sea grid, which thin \
dark-blue lines divide into width by height square cells; cell [x, y] lies between column lines x and x + 1 and row \
lines y and y + 1. (The lines measured in this trial's picture are given below.)

Fields:
- width, height: the grid's numbers of columns and rows (the grid is square).
- land: every island cell except the beach. The island (land and beach together) is one piece whose cells join edge \
to edge, and the beach has sea next to it. An island the reading lists as cells of a grid of another size is converted \
as one region, not cell by cell: land is each cell of the picture's 21 by 21 grid whose centre lies inside a listed \
cell. A beach cell the reading lists among the island cells is left out of land.
- beach: the light-coloured beach cell on the island's edge, the only place the pirates can land.
- ship: the cell of the pirate ship (marked with a star).
- map: the cell of the map (the green square).
- fetched_map: true when the pirates' dashed route goes from the ship to the map and then to the beach, false when it \
goes straight to the beach.
Null always means blank in this layout."""

DESCRIPTIONS = {"wu1": _WU_DESCRIPTION, "wu2": _WU_DESCRIPTION, "baker1": _BAKER_DESCRIPTION,
                "aboody1": _EGG_DESCRIPTION, "aboody2": _PIRATE_DESCRIPTION}
# Example tag paths shown in each request, by part (None: the whole scene): paths inside what the request asks for,
# present in every trial's scene, and a longer path under a shorter one (None where the part has no list or object).
_WU_PATHS = {None: (("goal", "frames/3/red", "display/0/time_left"), ("frames", "frames/5/red")),
             "layout": (("grid/width", "walls", "goal"), ("grid", "grid/height")),
             "agents_and_boxes": (("frames/3/red", "frames/3/boxes/0", "display/0/held"), ("frames", "frames/5/red")),
             "panel": (("display/0/time_left", "display/4/result"), ("display", "display/4/result"))}
PATH_EXAMPLES = {
    "wu1": _WU_PATHS,
    "wu2": _WU_PATHS,
    "baker1": {None: (("eating", "trucks/1/cell", "path/1"), ("path", "path/1")),
               "layout": (("size", "trucks/1/cell", "buildings/0/origin"), ("trucks", "trucks/1/cell")),
               "path_and_eating": (("path/1", "eating"), ("path", "path/1"))},
    "aboody1": {None: (("choice", "left/eggs/2/1", "right/prize_node"), ("left", "left/entrance")),
                "layout": (("left/eggs/2/1", "right/prize_node", "left/entrance"), ("left", "left/entrance")),
                "choice_and_route": (("choice",), None)},
    "aboody2": {None: (("ship", "land/3", "fetched_map"), ("land", "land/3")),
                "layout": (("ship", "land/3", "width"), ("land", "land/3")),
                "choice_and_route": (("fetched_map",), None)},
}

READING = """A reading of these pictures follows: entries filled in from the pictures by someone who saw them. It is \
all you know about what the pictures show.

Reading:
{text}"""
DEFINITIONS = "The reading uses these definitions:\n{context}"
LAYOUT = "Scene layout:\n{description}\n\nThe scene is one JSON object of this form (any value may also be null):\n" \
         "{skeleton}"
GEOMETRY_ABOODY1 = """Grid measured in this trial's picture, from the grid lines alone, by the egg-hunt scene reader \
(positions are pixels from the picture's top-left corner):
{fields}
The lines are {spacing:.1f} pixels apart on average."""
GEOMETRY_ABOODY2 = """Grid measured in this trial's picture, from the grid lines alone, by the pirate scene reader \
(positions are pixels from the picture's top-left corner):
Column lines at pixel columns {xs}: {columns} columns, x = 0 to {last_column}.
Row lines at pixel rows {ys}: {rows} rows, y = 0 to {last_row}.
The cells are {spacing:.1f} pixels wide on average."""
GROUP_NOTE = """The scene is translated in {count} parts, one request each, in this order: {order}. This request \
translates part {number}, {group}: in "scene" return only {fields}, in this form:
{skeleton}
Tag paths are the same as in the whole scene."""
EARLIER = "The parts translated before this one, which this part should agree with:\n{scene}"
WHOLE = ("Translate the reading into one scene of this layout: the scene the pictures show, as far as the reading "
         "tells it.", "the scene")
PART = ("Translate this part of the scene from the reading: as the pictures show it, as far as the reading tells it.",
        "this part")
TRANSLATION_TASK = """{opening}
- Fill in every value the reading states or implies. Convert values given in another unit, frame or name (for example \
pixels, fractions of the picture, another origin or other axes) into the layout's, using the geometry above. A \
coordinate frame that covers the whole picture spans the picture's real size, so scale its positions by the picture's \
size over the frame's extent. Where the reading's cell grid and the grid geometry given here disagree, the given \
geometry wins. Fill in values that follow from what the reading states, for example a value that stays the same from \
picture to picture.
- Write null only for a value that cannot be known from the reading. A list or object that cannot be known at all is \
null; [] is a list known to be empty.
- Tag every value: "stated" if the reading gives it (in any unit, frame or wording), "filled_in" if you worked it out \
from what the reading gives, or "blank" if it is null because it cannot be known. A null the layout gives a meaning \
is tagged as any value is.
- Write the tags as an object from paths to tags. A path is the keys and list indices from the top of the scene \
joined with "/", such as {paths}. The tag of a path covers every value under it, and a longer path overrides a \
shorter one{override}. Every value needs a tag.
Return only the JSON object {{"scene": <{scene}>, "tags": <the tags>}}."""
OVERRIDE = ': {{"{short}": "stated", "{long}": "filled_in"}} tags every value under {short} "stated" except {long}'
CORRECTION = "\nThe previous answer failed the structure check: {faults}. Return the complete JSON object."
CUT_OFF = "the reply was cut off at the limit of {tokens} tokens"


def leaves(scene, path=""):
    """Yield (path, value) for every leaf of scene, under path.

    A leaf is None, a bool, an int, a float, a str, or a list of exactly two numbers (a cell or point); dicts and other
    lists are recursed into. The path is the keys and list indices joined with "/" (frames/3/red, trucks/1/cell,
    path/4, eating); a None where the layout has a container is a blank leaf at that path. Raise TypeError for any
    other value."""
    if _is_leaf(scene):
        yield path, scene
    elif isinstance(scene, dict):
        for key, value in scene.items():
            yield from leaves(value, _join(path, key))
    elif isinstance(scene, list):
        for index, value in enumerate(scene):
            yield from leaves(value, _join(path, str(index)))
    else:
        raise TypeError(f"not a scene value at {path or 'the scene'}: {scene!r}")


def _is_leaf(value):
    return (value is None or type(value) in (bool, int, float, str)
            or (isinstance(value, list) and len(value) == 2 and all(type(v) in (int, float) for v in value)))


def _join(path, key):
    return f"{path}/{key}" if path else str(key)


def _under(prefix, path):
    """Return whether path is prefix or lies under it."""
    return path == prefix or path.startswith(prefix + "/")


def matches(pattern, path):
    """Return whether path lies under pattern, a path whose "*" segments stand for any key or list index."""
    wanted, segments = pattern.split("/"), path.split("/")
    return len(segments) >= len(wanted) and all(w in ("*", s) for w, s in zip(wanted, segments))


def group_of(task, path):
    """Return the part of GROUPS that holds path, a leaf path of task's layout. Raise ValueError when none does."""
    for group, patterns in GROUPS[task]:
        if any(matches(pattern, path) for pattern in patterns):
            return group
    raise ValueError(f"no part of {task}'s scene holds {path}")


def _restricted(layout, value):
    """Return value with only the keys of layout, at every depth."""
    if layout.kind == "dict" and isinstance(value, dict):
        return {name: _restricted(field, value[name]) for name, field in layout.fields}
    if layout.kind == "list" and isinstance(value, list):
        return [_restricted(layout.item, item) for item in value]
    return value


def written(task, scene):
    """Return the part of a scene of task that the translator writes (its LAYOUTS keys): for wu1 and wu2 without the
    fields derived from the frames, the scene itself for the other tasks."""
    return _restricted(LAYOUTS[task], scene)


def _frames_known(frames):
    """Return whether every frame cell that with_paths needs (red, blue and every box) is given."""
    return isinstance(frames, list) and all(
        isinstance(frame, dict) and frame["red"] is not None and frame["blue"] is not None
        and isinstance(frame["boxes"], list) and all(box is not None for box in frame["boxes"]) for frame in frames)


def derived(task, scene):
    """Return the full scene of task (drawing.true_scene's layout) from the translator's scene: for wu1 and wu2 the box
    starts and ends, box tracks and paths from tasks/wu_frames.with_paths, all null when a frame cell they need is
    blank, and each display entry's boxes copied from its frame (null when the frame is); the scene itself for the
    other tasks. Raise ValueError when with_paths does (the number of boxes changes between frames)."""
    if task not in WU_TASKS:
        return scene
    frames = scene["frames"]
    tracks = dict(boxes=None, box_tracks=None, red_path=None, blue_path=None)
    if _frames_known(frames):
        tracks = {key: value for key, value in with_paths(dict(frames=frames)).items() if key in tracks}
    display = scene["display"]
    if isinstance(display, list):
        display = [None if entry is None else
                   dict(boxes=None if frames is None or frames[index] is None else frames[index]["boxes"], **entry)
                   for index, entry in enumerate(display)]
    return dict(grid=scene["grid"], walls=scene["walls"], goal=scene["goal"], frames=frames, **tracks,
                display=display)


def _owners(task, key):
    """Return the parts that hold a top-level key: {None: part} when one part holds it whole, else {field: part} for
    each field of its entries, in the layout's order."""
    owners = {}
    for group, patterns in GROUPS[task]:
        for pattern in patterns:
            if pattern == key:
                owners[None] = group
            elif pattern.startswith(key + "/*/"):
                owners[pattern.split("/")[2]] = group
    if None in owners:
        return owners
    item = dict(LAYOUTS[task].fields)[key].item
    return {name: owners[name] for name, _ in item.fields}


def part_layout(task, group):
    """Return the layout of the part of task's scene that group translates in the grouped mode."""
    patterns = dict(GROUPS[task])[group]
    fields = []
    for key, field in LAYOUTS[task].fields:
        subs = [pattern.split("/")[2] for pattern in patterns if pattern.startswith(key + "/*/")]
        if key in patterns:
            fields.append((key, field))
        elif subs:
            item = field.item._replace(fields=tuple((name, f) for name, f in field.item.fields if name in subs))
            fields.append((key, field._replace(item=item)))
    return Layout("dict", fields=tuple(fields))


def _part_fields(task, group):
    """Return the fields of group's part as the request names them."""
    named = []
    for key, field in part_layout(task, group).fields:
        if field.kind == "list" and key not in dict(GROUPS[task])[group]:
            subs = [name for name, _ in field.item.fields]
            each = "one entry per picture" if field.length == PICTURES else "every entry"
            named.append(f"{key} ({each}, each with only {' and '.join(subs)})")
        else:
            named.append(key)
    return ", ".join(named[:-1]) + " and " + named[-1] if len(named) > 1 else named[0]


def skeleton(layout):
    """Return the JSON form of a scene of layout, with each value's type in its place."""
    if layout.kind == "pair":
        text = "[int, int]"
    elif layout.kind == "int":
        text = "int"
    elif layout.kind == "bool":
        text = "true|false"
    elif layout.kind == "enum":
        text = "|".join(json.dumps(choice) for choice in layout.choices)
    elif layout.kind == "dict":
        text = "{" + ", ".join(f'"{name}": {skeleton(field)}' for name, field in layout.fields) + "}"
    elif layout.length == PICTURES:
        text = f"[{skeleton(layout.item)}, ... one per picture]"
    elif layout.length is not None:
        text = "[" + ", ".join([skeleton(layout.item)] * layout.length) + "]"
    else:
        text = f"[{skeleton(layout.item)}, ...]"
    return text + "|null" if layout.nullable else text


def layout_description(task):
    """Return task's fixed scene layout description: the fields and their meanings, the cell coordinate convention and
    how cells sit in the picture, and the JSON form of the scene."""
    return LAYOUT.format(description=DESCRIPTIONS[task], skeleton=skeleton(LAYOUTS[task]))


def grid_geometry(task, trial):
    """Return the grid measured in trial's picture by task's scene reader (aboody1: grid.locate, aboody2:
    grid.boundaries): the grid lines and their spacing in pixels, never an object. None for wu1, wu2 and baker1, whose
    grid has a fixed place given in the layout description."""
    if task not in MEASURED:
        return None
    with Image.open(ROOT / trial["images"][0]) as picture:
        image = picture.convert("RGB")
    if task == "aboody1":
        axes = locate(image)
        fields = "\n".join(f"{side} field: vertical lines x = 0 to {len(xs) - 1} at pixel columns {xs}; horizontal "
                           f"lines y = 0 to {len(ys) - 1} at pixel rows {ys}." for side, (xs, ys) in axes.items())
        spacing = mean(abs(b - a) for xs, ys in axes.values() for line in (xs, ys) for a, b in zip(line, line[1:]))
        return GEOMETRY_ABOODY1.format(fields=fields, spacing=spacing)
    xs, ys = boundaries(image)
    spacing = mean(abs(b - a) for line in (xs, ys) for a, b in zip(line, line[1:]))
    return GEOMETRY_ABOODY2.format(xs=xs, ys=ys, columns=len(xs) - 1, last_column=len(xs) - 2, rows=len(ys) - 1,
                                   last_row=len(ys) - 2, spacing=spacing)


class Source(NamedTuple):
    """What the translator gets for one reading."""

    header: list           # the trial's instruction text without its pictures (a prompt list)
    text: str              # the reading text, as components 4-8 receive it
    candidate: dict        # the reading's format
    pictures: int          # the number of pictures the trial shows
    size: str              # the pictures' size in pixels (proposer.picture_size)
    geometry: str | None   # grid_geometry of the trial


def source_of(task, trial, header, text, candidate):
    """Return what the translator gets for one reading of trial in task."""
    return Source(header, text, candidate, len(trial["images"]),
                  picture_size(stimulus(trial, TASKS[task].representation)), grid_geometry(task, trial))


def definitions_carried(text, candidate):
    """Return whether text carries candidate's coordinate frame and every entry's definition, as run_task writes a
    reading (comparison.render)."""
    frame = "frame" not in candidate or json.dumps(candidate["frame"], ensure_ascii=False) in text
    return frame and all(entry["definition"] in text for entry in candidate["entries"])


def _pictures_line(count, size):
    if count == 1:
        return f"The trial has 1 picture (Frame 0). You do not see it. {size}"
    return (f"The trial has {count} pictures (Frame 0 to Frame {count - 1}, in the order shown). You do not see them. "
            f"{size}")


def translation_prompt(task, source, group=None, earlier=None):
    """Return the translation request of one reading (source) of task: the whole scene, or with group that part of it
    after earlier, the scene of the parts translated before it (None for the first part)."""
    # The header ends with a blank line (forced_choice.header).
    pieces = [source.header, _pictures_line(source.pictures, source.size), "\n\n", READING.format(text=source.text)]
    if not definitions_carried(source.text, source.candidate):
        named = [entry["name"] for entry in source.candidate["entries"]]
        pieces += ["\n\n", DEFINITIONS.format(context=format_context(source.candidate, named))]
    pieces += ["\n\n", layout_description(task)]
    if source.geometry is not None:
        pieces += ["\n\n", source.geometry]
    if group is not None:
        order = [name for name, _ in GROUPS[task]]
        if earlier is not None:
            pieces += ["\n\n", EARLIER.format(scene=json.dumps(earlier))]
        pieces += ["\n\n", GROUP_NOTE.format(count=len(order), order=", ".join(order), number=order.index(group) + 1,
                                             group=group, fields=_part_fields(task, group),
                                             skeleton=skeleton(part_layout(task, group)))]
    paths, override = PATH_EXAMPLES[task][group]
    opening, scene = WHOLE if group is None else PART
    pieces += ["\n\n", TRANSLATION_TASK.format(
        opening=opening, scene=scene, paths=", ".join(f'"{p}"' for p in paths),
        override="" if override is None else OVERRIDE.format(short=override[0], long=override[1]))]
    return join(*pieces)


def _shape_faults(layout, value, path, pictures, faults, failed):
    """Add to faults where value does not have layout's type or fixed length (null fits any field), and to failed the
    paths whose type is wrong or which the layout does not have."""
    where = path or "the scene"
    if value is None:
        return
    fault = None
    if layout.kind == "pair":
        if not (isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value)):
            fault = "expected [x, y], two integers, or null"
    elif layout.kind == "int":
        if type(value) is not int:
            fault = "expected an integer or null"
    elif layout.kind == "bool":
        if type(value) is not bool:
            fault = "expected true, false or null"
    elif layout.kind == "enum":
        if not isinstance(value, str) or value not in layout.choices:
            fault = f"expected one of {', '.join(map(json.dumps, layout.choices))} or null"
    elif layout.kind == "dict":
        if not isinstance(value, dict):
            fault = "expected an object or null"
        else:
            names = [name for name, _ in layout.fields]
            missing = [name for name in names if name not in value]
            extra = sorted(set(value) - set(names))
            if missing:
                faults.append(f"{where}: missing keys {', '.join(missing)}")
            if extra:
                faults.append(f"{where}: unexpected keys {', '.join(extra)}")
            failed.update(_join(path, key) for key in [*missing, *extra])
            for name, field in layout.fields:
                if name in value:
                    _shape_faults(field, value[name], _join(path, name), pictures, faults, failed)
    elif not isinstance(value, list):
        fault = "expected a list or null"
    else:
        length = pictures if layout.length == PICTURES else layout.length
        if length is not None and len(value) != length:
            each = f"one per picture ({pictures})" if layout.length == PICTURES else f"exactly {length}"
            faults.append(f"{where}: has {len(value)} entries; the layout has {each}")
        for index, item in enumerate(value):
            _shape_faults(layout.item, item, _join(path, str(index)), pictures, faults, failed)
    if fault is not None:
        faults.append(f"{where}: {fault}")
        failed.add(path)


def _layout_at(layout, path):
    """Return the layout of the value at path, or None where the layout has no such value."""
    for segment in path.split("/") if path else ():
        if layout.kind == "dict":
            layout = dict(layout.fields).get(segment)
        elif layout.kind == "list":
            layout = layout.item
        else:
            return None
        if layout is None:
            return None
    return layout


def _node_paths(value, path=""):
    """Yield the path of every list, object and leaf in value, below the scene itself."""
    if path:
        yield path
    if not _is_leaf(value):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            yield from _node_paths(item, _join(path, str(key)))


def _tag_faults(layout, scene, tags, failed):
    """Return the tag faults of scene and the tag of each of its leaves. The rule that a null is blank unless its field
    gives null a meaning is not applied under a path in failed (its shape is wrong)."""
    nodes = set(_node_paths(scene))
    faults = [f'the tag path "{key}" names no part of the scene' for key in tags if key not in nodes]
    found = {}
    for path, value in leaves(scene):
        segments = path.split("/")
        key = next((k for k in ("/".join(segments[:n]) for n in range(len(segments), 0, -1)) if k in tags), None)
        if key is None:
            faults.append(f"{path} has no tag")
            continue
        tag = tags[key]
        if tag == "blank" and value is not None:
            faults.append(f"{path} is tagged blank but has a value")
        elif value is None and tag != "blank" and not any(_under(bad, path) for bad in failed):
            field = _layout_at(layout, path)
            if field is None or not field.nullable:
                faults.append(f"{path} is null, which here means blank, but is tagged {tag}")
        found[path] = tag
    return faults, found


def structure_faults(task, layout, reply, pictures):
    """Return the structure faults of a decoded reply to a translation request of task whose scene has layout (the
    task's layout or a part of it), for a trial of pictures pictures, and the tag of every leaf of its scene ({} when
    there are faults).

    The reply is {"scene", "tags"}; the scene has exactly the layout's keys, each value its field's type or null, and
    the lengths the layout fixes; every tag key names a part of the scene and every leaf gets the tag of the longest
    key that is its path or lies above it; a leaf tagged "blank" is null, and a null leaf is "blank" unless its field
    gives null a meaning (Layout.nullable). The tags are checked even when the shape is not, so that every fault goes
    into the one correction. For wu1 and wu2, frames whose cells are all given must let with_paths derive the box
    tracks."""
    if not isinstance(reply, dict) or set(reply) != {"scene", "tags"}:
        return ['the reply must be a JSON object with exactly the keys "scene" and "tags"'], {}
    scene, tags = reply["scene"], reply["tags"]
    faults, failed, found = [], set(), {}
    if not isinstance(scene, dict):
        faults.append("scene must be an object with the layout's keys")
    else:
        _shape_faults(layout, scene, "", pictures, faults, failed)
    tags_valid = isinstance(tags, dict) and all(tag in TAGS for tag in tags.values())
    if not tags_valid:
        faults.append('tags must be an object from paths to "stated", "filled_in" or "blank"')
    if isinstance(scene, dict) and tags_valid:
        tag_faults, found = _tag_faults(layout, scene, tags, failed)
        faults.extend(tag_faults)
    if (task in WU_TASKS and isinstance(scene, dict) and "frames" in scene
            and not any(_under("frames", bad) for bad in failed) and _frames_known(scene["frames"])):
        try:
            with_paths(dict(frames=scene["frames"]))
        except ValueError as error:
            faults.append(f"frames: {error}")
    return faults, {} if faults else found


def _decoded(raw):
    """Return the JSON object in a reply's text, with repeated keys refused. Raise ValueError otherwise."""
    if not isinstance(raw, str):
        raise ValueError("the reply has no final answer")
    return json.loads(raw, object_pairs_hook=_unique_object)


def _shown(faults):
    more = len(faults) - FAULTS_SHOWN
    return "; ".join(faults[:FAULTS_SHOWN]) + (f"; and {more} more" if more > 0 else "")


def ask(client, task, prompt, layout, pictures, position):
    """Ask prompt at position (which names the stage) with attempt 1, and once more with attempt 2 when the reply
    fails the structure check, the prompt then carrying the faults; each attempt has the largest reply room the service
    allows. A reply the service cut off at max_tokens (finish
    reason "length"; a completion without a finish reason is read as not cut off) is a fault of its own. Return (scene
    or None, leaf tags, faults left, the first attempt's faults or None). A transport failure returns its reason
    without a correction."""
    request, first, faults = prompt, None, []
    for attempt in range(1, TRANSLATION_ATTEMPTS + 1):
        try:
            out = client.chat([{"role": "user", "content": message_content(request)}],
                              position=dict(position, attempt=attempt), max_tokens=SCENE_TRANSLATION_TOKENS,
                              response_format={"type": "json_object"})
        except TransportFailure as error:
            return None, {}, [f"transport failure: {error}"], first
        # Read as client.text does: a completion without choices or a message raises.
        choice = out["choices"][0]
        if choice.get("finish_reason") == "length":
            faults = [CUT_OFF.format(tokens=SCENE_TRANSLATION_TOKENS)]
        else:
            try:
                reply = _decoded(choice["message"]["content"])
            except ValueError as error:
                faults = [f"the reply is not one valid JSON object: {error}"]
            else:
                faults, tags = structure_faults(task, layout, reply, pictures)
                if not faults:
                    return reply["scene"], tags, [], first
        if first is None:
            first = faults
        request = join(prompt, CORRECTION.format(faults=_shown(faults)))
    return None, {}, faults, first


def merged(task, parts):
    """Return the scene and leaf tags made of translated parts ({group: (scene part, leaf tags)}), in the layout's
    order. A key no given part holds is left out; a field of the entries of a list held by a part whose list, or entry,
    is null is null and blank."""
    scene, tags = {}, {}
    for key, _ in LAYOUTS[task].fields:
        owners = _owners(task, key)
        if None in owners:
            if owners[None] in parts:
                part, part_tags = parts[owners[None]]
                scene[key] = part[key]
                tags.update((path, tag) for path, tag in part_tags.items() if _under(key, path))
            continue
        held = [(name, parts[group]) for name, group in owners.items() if group in parts]
        if not held:
            continue
        lists = [part[key] for _, (part, _) in held]
        if all(value is None for value in lists):
            scene[key], tags[key] = None, "blank"
            continue
        lengths = {len(value) for value in lists if value is not None}
        if len(lengths) != 1:
            raise ValueError(f"the parts give {key} lists of different lengths {sorted(lengths)}")
        entries = []
        for index in range(lengths.pop()):
            entry = {}
            for name, (part, part_tags) in held:
                value = None if part[key] is None else part[key][index]
                path = f"{key}/{index}/{name}"
                if value is None:
                    entry[name], tags[path] = None, "blank"
                else:
                    entry[name] = value[name]
                    tags.update((p, tag) for p, tag in part_tags.items() if _under(path, p))
            entries.append(entry)
        scene[key] = entries
    return scene, tags


def _note(kind, position, faults):
    return dict(kind=kind, trial=position["trial"], candidate=position["format"], reading_index=position["reading"],
                group=position.get("group"), faults=faults)


def translate_reading(client, task, source, mode, position):
    """Translate one reading (source) of task in mode, asking at position (stage, task, trial, format and reading).
    Return its record and its diagnostics: a corrected reply (corrected_scene_translation) and a reply still invalid
    after its correction or failed in transport (invalid_scene_translation)."""
    notes = []

    def checked(prompt, layout, where):
        scene, tags, faults, first = ask(client, task, prompt, layout, source.pictures, where)
        if first is not None and scene is not None:
            notes.append(_note("corrected_scene_translation", where, first))
        if scene is None:
            notes.append(_note("invalid_scene_translation", where, faults))
        return scene, tags, faults

    if mode == "one_request":
        scene, tags, faults = checked(translation_prompt(task, source), LAYOUTS[task], position)
        full = None if scene is None else derived(task, scene)
        return dict(scene=full, tags=tags, faults=faults, mode=mode), notes
    if mode != "grouped":
        raise ValueError(f"unknown scene translation mode {mode!r}; the modes are {', '.join(MODES)}")
    parts = {}
    for group, _ in GROUPS[task]:
        earlier = merged(task, parts)[0] if parts else None
        scene, tags, faults = checked(translation_prompt(task, source, group, earlier), part_layout(task, group),
                                      dict(position, group=group))
        if scene is None:
            return dict(scene=None, tags={}, faults=[f"{group}: {fault}" for fault in faults], mode=mode,
                        parts={name: dict(scene=part, tags=part_tags) for name, (part, part_tags) in parts.items()}), \
                notes
        parts[group] = scene, tags
    scene, tags = merged(task, parts)
    return dict(scene=derived(task, scene), tags=tags, faults=[], mode=mode), notes


class Inputs(NamedTuple):
    """What scene translation reads, per trial, in the order of the task's trials (or of a pilot's)."""

    ids: list
    trials: list        # the task loader's trials (pictures and truth)
    headers: list       # the instruction text without its pictures
    readings: list      # format -> the reading texts, in run_task's order of valid readings
    indices: list       # format -> each reading's index in run_task
    formats: list       # format -> the format
    names: list         # the formats


def saved_inputs(task, folder, pilot=None):
    """Return the inputs of scene translation from run_task's saved readings of task in folder (its run folder), for
    every trial or the first pilot trials. The headers are the instruction text without its pictures, as the main
    model's component 6 and the checks receive it (ablations_4_7.saved.readings). Raise ValueError for a trial with no
    saved readings and FileNotFoundError for a missing readings file."""
    config = TASKS[task]
    data = config.loader.load(task)
    trials = data["trials"] if pilot is None else data["trials"][:pilot]
    names = list(CANDIDATE_ORDER)
    representations = load_representations(folder, format_candidates=names)
    missing = [trial["id"] for trial in trials if trial["id"] not in representations]
    if missing:
        raise ValueError(f"run_task's readings in {folder} have no trials {missing}")
    prefix = instruction_header(data, config.introduction, with_pictures=False)

    def by_format(field, default):
        return [{name: representations[t["id"]].get(field, {}).get(f"format_choice/{name}", default) for name in names}
                for t in trials]

    return Inputs(ids=[t["id"] for t in trials], trials=trials,
                  headers=[forced_choice.header(t["instructions"], config.introduction) if t.get("instructions")
                           else prefix for t in trials],
                  readings=by_format("readings", []), indices=by_format("reading_indices", []),
                  formats=by_format("formats", None), names=names)


def text_hash(text):
    """Return the SHA-256 of a reading's text, as hex."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def translate_trials(client, task, given, mode, failures, position):
    """Translate every reading of every trial of given (Inputs) in mode, at position (the task) with the stage and
    each trial, format and reading's index in run_task. Return one output per trial: its id, and by format each
    reading's index in run_task and record, with text_sha256 (text_hash of the reading's text). Add the diagnostics to
    failures, in reading order."""
    jobs = [(i, name, j) for i in range(len(given.ids)) for name in given.names
            for j in range(len(given.readings[i][name]))]
    # The picture size and grid are the trial's: measured once per trial.
    trials = [source_of(task, trial, header, None, None) for trial, header in zip(given.trials, given.headers)]

    def translate(job):
        i, name, j = job
        source = trials[i]._replace(text=given.readings[i][name][j], candidate=given.formats[i][name])
        return translate_reading(client, task, source, mode, dict(position, stage=STAGE, trial=given.ids[i],
                                                                   format=name, reading=given.indices[i][name][j]))

    results = dict(zip(jobs, ordered_map(client, translate, jobs), strict=True))
    for job in jobs:
        failures.extend(dict(note, mode=mode) for note in results[job][1])
    return [dict(id=t, indices={name: given.indices[i][name] for name in given.names},
                 readings={name: [dict(results[i, name, j][0], text_sha256=text_hash(given.readings[i][name][j]))
                                  for j in range(len(given.readings[i][name]))] for name in given.names})
            for i, t in enumerate(given.ids)]
