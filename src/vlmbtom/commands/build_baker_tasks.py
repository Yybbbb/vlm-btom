"""Rebuild Baker task JSON and images from the released experiment sources."""
import argparse
import csv
import os
import json
import re
import subprocess

import numpy as np
from PIL import GifImagePlugin, Image

from vlmbtom.config import BAKER_CAMPUS_SOURCE, ROOT, SOURCE_ROOT, TASK_ROOT, require_source
from vlmbtom.tasks.baker import CUISINES
from vlmbtom.tasks import baker_pictures as pictures
from vlmbtom.tasks import instruction_rule

BASE = BAKER_CAMPUS_SOURCE
DATA = BASE / "data"
OUT = TASK_ROOT / "baker1"
HALL = SOURCE_ROOT / "BToM/WhatisWhere"
HALL_OUT = TASK_ROOT / "baker2"
# MATLAB GUIDE handles for the released campus response screen.
HEADER_HANDLE = 1
DESIRE_QUESTION_HANDLE = 2
FIRST_DESIRE_OPTION_HANDLE = 3
BELIEF_QUESTION_HANDLES = (36, 40)
FIRST_BELIEF_OPTION_HANDLE = 37
CAMPUS_SCALE = (1, 7)
CAMPUS_SESSION_COUNT = 16
CAMPUS_QUESTION_COUNT = 6
# names.m: six lists (female and male, alternating) of 26 names. Each scenario's student is drawn as
# run_experiment.m draws it, ind2sub([6 26], randperm(n_cond)), with a fixed seed for the permutation.
STUDENT_NAME_LISTS, STUDENT_NAME_ROWS = 6, 26
STUDENT_NAME_SEED = 0
VISIBILITY_TOLERANCE = 1e-12
HALL_SCALE = (0, 10)
HALL_GRID_STRIDE = pictures.HALL_COLUMNS
HALL_ENTRANCE = 4
HALL_MISSING_VALUE = "-1"
OFF_GRID_STATE = 19
ENTER_HALL_ACTION = 6
MOVE_OFFSETS = {1: -1, 2: 1, 3: -HALL_GRID_STRIDE, 4: HALL_GRID_STRIDE}
HALL_CORRIDOR_ROW = 2
NORTH_BRANCH_COLUMN = 3
CONFIGURATION_COUNT = 6
INTRO_PATH_COUNT = 3
MAIN_PATH_COUNT = 16
HALL_PARTICIPANT_COUNT = 176
SPOTS = {"north": 16, "west": 13, "east": 18}
HALLWAYS = {"north": [10, 16], "west": [7, 13], "east": [12, 18]}
CARTS = {"A": "Afghani", "B": "Burmese", "C": "Colombian"}


def cell(state, size):
    """Return one-based bottom-left cell coordinates from a MATLAB state and grid size."""
    return [1 + (state - 1) % size[0], 1 + ((state - 1) // size[0]) % size[1]]


def queries(name, pronoun):
    """Extract layout-one format strings and return six query records filled in for the student's name and pronoun.

    As in expt_bel_des_inf1.m, a name ending in "s" takes the possessive "s'" in the header line.
    """
    source = require_source(BASE / "code/expt_bel_des_inf1.m", "Baker campus question wording").read_text()
    def lines(handle):
        """Read the literal sprintf templates for a GUIDE text handle."""
        return [s.replace("''", "'") for s in re.findall(
            rf"set\(handles.text{handle},'string',sprintf\('((?:''|[^'])*)'", source)]
    header = lines(HEADER_HANDLE)[0 if name.endswith("s") else 1] % name
    belief = [lines(BELIEF_QUESTION_HANDLES[0])[0] % (name, pronoun), lines(BELIEF_QUESTION_HANDLES[1])[0] % pronoun]
    result = []
    for index, cuisine in enumerate((*CUISINES, *CUISINES[1:], "none")):
        if index < len(CUISINES):
            domain = "desire"
            wording = [lines(DESIRE_QUESTION_HANDLE)[0] % name, lines(FIRST_DESIRE_OPTION_HANDLE + index)[0] % cuisine]
            anchors = ("Not at all", "Average", "Very much")
        else:
            domain = "belief"
            label = lines(FIRST_BELIEF_OPTION_HANDLE + index - len(CUISINES))[0]
            wording = belief + [label % cuisine if "%s" in label else label]
            anchors = ("Very unlikely", "Somewhat likely", "Very likely")
        result.append(dict(tag=f"{domain}_{cuisine.lower()}", prompt="\n".join([header, *wording]),
                           min=CAMPUS_SCALE[0], max=CAMPUS_SCALE[1], low_label=anchors[0], mid_label=anchors[1], high_label=anchors[2]))
    return result


def student_names():
    """Return the name lists of names.m in the order of fm_names, each a list of (name, pronoun, possessive, object)."""
    source = require_source(BASE / "code/names.m", "Baker campus student names").read_text()
    lists = {name: re.findall(r"'(\w+)','(\w+)','(\w+)','(\w+)'", body)
             for name, body in re.findall(r"^(\w+) = \{(.*?)\};", source, re.M | re.S)}
    order = re.search(r"^fm_names = \{([\w,]+)\};", source, re.M)[1].split(",")
    result = [lists[name] for name in order]
    assert len(result) == STUDENT_NAME_LISTS and all(len(rows) == STUDENT_NAME_ROWS for rows in result)
    return result


def visibility_error(scene, frame):
    """Return disagreement in square cells for campus truth scene at zero-based frame."""
    size = tuple(scene["size"])
    buildings = tuple(tuple(b["origin"] + b["size"]) for b in scene["buildings"])
    observer = tuple(scene["path"][frame])
    scale = pictures.SCALE
    w, h = size
    ox, oy = observer
    y, x = np.ogrid[:(h+1)*scale, :(w+1)*scale]
    x = (x + .5) / scale
    y = h + 1 - (y + .5) / scale
    inside = (x >= .5) & (x <= w+.5) & (y >= .5) & (y <= h+.5)
    dx = x - ox
    dy = y - oy
    independent = np.zeros_like(inside)
    for bx, by, width, height in buildings:
        left, bottom = bx-.5, by-.5
        tx, ux = (left-ox)/dx, (left+width-ox)/dx
        ty, uy = (bottom-oy)/dy, (bottom+height-oy)/dy
        enter = np.maximum(0, np.maximum(np.minimum(tx, ux), np.minimum(ty, uy)))
        leave = np.minimum(1, np.minimum(np.maximum(tx, ux), np.maximum(ty, uy)))
        independent |= enter <= leave + VISIBILITY_TOLERANCE
    mask = pictures.shadow_mask(size, buildings, observer)
    return np.count_nonzero(inside & (mask != independent)) / scale**2


def build():
    """Read archived MAT arrays and sprites, write task data and the drawer's visibility check over every frame."""
    from scipy.io import loadmat
    scenarios = loadmat(require_source(DATA/"stimuli.mat", "Baker campus stimulus array"),simplify_cells=True)["scenario"]
    sessions = [loadmat(p,simplify_cells=True,variable_names=["paths","cond_sub"])
                for p in sorted(require_source(DATA/"rawdata", "Baker campus participant sessions").glob("*.mat"))]
    assert len(sessions) == CAMPUS_SESSION_COUNT
    people = loadmat(require_source(DATA/"human_data.mat", "Baker campus participant ratings"),variable_names=["des_inf","bel_inf"])
    ratings = np.concatenate([people["des_inf"],people["bel_inf"]])
    script = require_source(BASE/"correlation_analysis.m", "Baker campus analysis exclusions").read_text()
    excluded = set(map(int,re.search(r"^excl=\[([\d ]+)\]",script,re.M)[1].split()))
    instructions, instruction_images = truck_familiarization(OUT / "familiarization")
    canonical = dict(reflection=[False,False],face=1,roles=CUISINES,name="Harold",pronoun="he")
    metadata = dict(task="baker1",instructions=instructions,instruction_images=instruction_images,
                    canonical=canonical,queries=queries(canonical["name"],canonical["pronoun"]))
    tags = [q["tag"] for q in metadata["queries"]]
    students = student_names()
    draws = np.random.default_rng(STUDENT_NAME_SEED).permutation(len(scenarios))
    records = []
    errors = []
    (OUT/"checks").mkdir(parents=True,exist_ok=True)
    for i,a in enumerate(scenarios):
        position = i+1
        ident = f"scenario-{position:02d}"
        name, pronoun, _, _ = students[draws[i] % STUDENT_NAME_LISTS][draws[i] // STUDENT_NAME_LISTS]
        cond = a["condition"].astype(int).tolist()
        path = sessions[0]["paths"][cond[2]-1]
        for session in sessions:
            assert np.array_equal(session["cond_sub"][:,i],cond),ident
            assert np.array_equal(session["paths"][cond[2]-1],path),ident
        world = a["world"][int(a["world_ind"])-1]
        size = world["graph_sz"].astype(int).tolist()
        def columns(key):
            """Return world coordinate columns as integer pairs."""
            return world[key].reshape(2,-1).T.astype(int).tolist()
        scene = dict(size=size,buildings=[dict(origin=p,size=s) for p,s in zip(columns("obst_pose"),columns("obst_sz"))],
                     parking_spots=columns("goal_space"),trucks=[dict(role=j+1,cuisine=c,cell=g.astype(int).tolist() or None)
                     for j,(c,g) in enumerate(zip(CUISINES,world["goal_pose"]))],
                     path=[cell(int(state),size) for state in path],finished=bool(a["finished"]),
                     irrational=bool(a["irrational"]),condition=cond,analysis_excluded=position in excluded)
        directory = OUT/ident
        directory.mkdir(exist_ok=True)
        images = []
        questions = []
        for j in range(len(path)+1):
            question = j == len(path)
            img = pictures.truck_question(scene) if question else pictures.truck_step(scene, j)
            file = directory/("question.png" if question else f"step-{j+1:02d}.png")
            img.save(file)
            errors.append(visibility_error(scene, 0 if question else j))
            (questions if question else images).append(os.path.relpath(file, ROOT))
        assert np.all(np.isin((ratings[:,i]!=0).sum(axis=0),[0, CAMPUS_QUESTION_COUNT])),ident
        trial = dict(id=ident,position=position,images=images,question_images=questions,queries=queries(name,pronoun),
                     truth=scene)
        records.append(dict(trial=trial,ratings={tag:[int(v) or None for v in row] for tag,row in zip(tags,ratings[:,i])}))
    output = dict(metadata=metadata,participants=[f"p{j:02d}" for j in range(1, CAMPUS_SESSION_COUNT + 1)],records=records)
    (OUT/"data.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    (OUT/"checks/visibility.json").write_text(json.dumps(dict(max_disagreement_square_cells=max(errors)))+"\n")


# The canonical familiarization: Harold, the Korean, Lebanese and Mexican trucks in that order, face 1.
FAMILIARIZATION_NAMES = ("Harold", "he", "his")
FAMILIARIZATION_FRAME_SECONDS = 1
# Familiarization text about the interface, not sent: the "Next" button and the animation status lines.
INTERFACE_PROMPT = re.compile(r'"Next"|Animation (?:started|finished)\.')
# The CogGym module of each familiarization screen (instruction_rule; each screen's class and reason are listed in
# website/code/tasks.md). Screens that walk through Harold's example are demo modules, left out. Screen 16 explains
# in its text and opens the first walk-through in its picture: its text is an instruction module and its picture a
# demo module. Every other screen is an instruction module.
FAMILIARIZATION_DEMO_SCREENS = (17, 21)
FAMILIARIZATION_DEMO_PICTURES = (16,)


def _matlab_pairs(text):
    """Return the [a;b] column pairs in a MATLAB expression, in order."""
    return [[int(a), int(b)] for a, b in re.findall(r"\[(\d+);(\d+)\]", text)]


def familiarization_scenarios():
    """Read the example scenarios and path of expt_familiarization_scenario.m as campus scenes."""
    source = require_source(BASE / "code/expt_familiarization_scenario.m", "Baker campus familiarization scenarios").read_text()
    scenarios = {}
    for index, field, value in re.findall(r"scenario\{(\d+)\}\.(\w+) = (.*);", source):
        scenarios.setdefault(int(index), {})[field] = value
    path = [int(state) for state in re.search(r"^path = \[([\d ]+)\];", source, re.M)[1].split()]
    scenes = {}
    for index, fields in scenarios.items():
        size, = _matlab_pairs(fields["graph_sz"])
        poses = [_matlab_pairs(pose) for pose in re.findall(r"\[[^\[\]]*\]", fields["goal_pose"])]
        scenes[index] = dict(size=size, parking_spots=_matlab_pairs(fields["goal_space"]),
                             buildings=[dict(origin=o, size=z) for o, z in zip(_matlab_pairs(fields["obst_pose"]),
                                                                              _matlab_pairs(fields["obst_sz"]), strict=True)],
                             trucks=[dict(cuisine=c, cell=pose[0] if pose else None) for c, pose in zip(CUISINES, poses, strict=True)])
    return scenes, path


def _familiarization_string(expression):
    """Evaluate a MATLAB annotation string cell such as {d.name{1},'thinks...'} or {sprintf('%s truck',d.truck{2})}."""
    def value(group, index):
        return (FAMILIARIZATION_NAMES if group == "name" else CUISINES)[int(index) - 1]
    lines = []
    for item in re.findall(r"sprintf\([^)]*\)|d\.\w+\{\d+\}|'[^']*'", expression):
        if item.startswith("sprintf"):
            template = re.search(r"'([^']*)'", item)[1]
            lines.append(template % tuple(value(*m) for m in re.findall(r"d\.(name|truck)\{(\d+)\}", item)))
        elif item.startswith("d."):
            lines.append(value(*re.match(r"d\.(name|truck)\{(\d+)\}", item).groups()))
        else:
            lines.append(item.strip("'"))
    return "\n".join(lines)


def _familiarization_annotations(block):
    """Return the annotations a display_frame case adds after drawing, in figure fractions."""
    notes = []
    for kind, numbers, options in re.findall(r"annotation\(d\.h_fig,'(\w+)',(\[[^\]]*\](?:,\[[^\]]*\])?)(.*?)\);", block, re.S):
        values = [list(map(float, group.split())) for group in re.findall(r"\[([^\]]*)\]", numbers)]
        points = re.search(r"'fontsize',(\d+)", options)
        text = re.search(r"'String',(\{(?:[^{}]|\{[^{}]*\})*\})", options)
        note = dict(kind=kind, points=int(points[1]) if points else None, bold="'fontweight','bold'" in options,
                    text=_familiarization_string(text[1]) if text else None)
        if kind == "textbox":
            note["box"], = values
        else:
            note["x"], note["y"] = values
        notes.append(note)
    return notes


def _save_every_frame(file, frames):
    """Write frames to file as one looping GIF, FAMILIARIZATION_FRAME_SECONDS per frame, keeping every frame.

    Pillow's save_all folds a frame identical to the one before into it, which would drop a click-through
    step where the agent stays in place. Each frame is written whole here, with its own colour table.
    """
    paletted = [frame.convert("P", palette=Image.Palette.ADAPTIVE) for frame in frames]
    header, _ = GifImagePlugin.getheader(paletted[0], info=dict(loop=0))
    with file.open("wb") as stream:
        stream.write(b"".join(header))
        for frame in paletted:
            stream.write(b"".join(GifImagePlugin.getdata(frame, duration=FAMILIARIZATION_FRAME_SECONDS * 1000,
                                                         include_color_table=True)))
        stream.write(b";")


def truck_familiarization(directory):
    """Return the familiarization screens that CogGym's rule sends as instruction text, each screen's picture
    marked after its text, and the pictures sent.

    Text: the final text of each display_frame case of expt_familiarization.m, giving the lines a
    screen adds to the screen before or, on a new page, its whole text, without the interface prompts
    (INTERFACE_PROMPT). Pictures: each case's path_anim drawing redrawn with the campus drawer, with its
    annotations; a call that is not animated shows only its last state, and a click-through animation is one
    GIF of all its frames. Every screen's picture is written to directory. Each screen is a CogGym module
    (FAMILIARIZATION_DEMO_SCREENS, FAMILIARIZATION_DEMO_PICTURES); the screens sent, those left with text or
    a picture, are numbered from 1.
    """
    source = require_source(BASE / "code/expt_familiarization.m", "Baker campus familiarization instructions").read_text()
    source = re.sub(r"\.\.\.[ \t]*\n\s*", " ", source)
    body = source[source.index("function display_frame"):]
    blocks = re.split(r"^\s*case (\d+)\s*$", body[:body.index("otherwise")], flags=re.M)[1:]
    scenes, path = familiarization_scenarios()
    directory.mkdir(parents=True, exist_ok=True)
    fields, isovist, previous = {}, False, []
    modules = []
    for number, block in zip(blocks[::2], blocks[1::2], strict=True):
        for name, expression in re.findall(r"^\s*(s\d+) = sprintf\((.*)\);", block, re.M):
            template = "".join(re.findall(r"'((?:''|[^'])*)'", expression)).replace("''", "'")
            arguments = []
            for group, index, initial in re.findall(r"d\.(name|truck)\{(\d+)\}(\(1\))?", expression):
                value = (FAMILIARIZATION_NAMES if group == "name" else CUISINES)[int(index) - 1]
                arguments.append(value[0] if initial else value)
            fields[name] = template % tuple(arguments)
        update = re.findall(r"set\(handles.text2,'string',\{(.*?)\}\)", block)[-1]
        lines = []
        for row in re.findall(r"\[[^\]]+\]|s\d+|''", update):
            names = re.findall(r"s\d+", row)
            kept = [fields[k] for k in names if not INTERFACE_PROMPT.search(fields[k])]
            if names and not kept:
                continue
            lines.append(" ".join(kept))
        screen = int(number) + 1
        new_page = not (previous and lines[:len(previous)] == previous)
        text = "\n".join(lines if new_page else lines[len(previous):]).strip("\n")
        previous = lines
        frames = []
        unknown = None
        for statement in re.findall(r"d\.options\.isovist = (true|false)|options_tmp\.goal_text\{(\d)\} = '\?'|"
                                    r"si=(\d+);\s*path_anim\(d\.scenario\{si\},ind2subv\(d\.scenario\{si\}\.graph_sz,"
                                    r"(\[?d\.path(?:\(1\))?[\d ]*\]?)\)',\[\],(\w+(?:\.\w+)?)\)", block):
            switch, role, scenario, states, options = statement
            if switch:
                isovist = switch == "true"
            elif role:
                unknown = int(role) - 1
            else:
                cells = [cell(state, scenes[int(scenario)]["size"]) for state in
                         ([path[0]] if "path(1)" in states else path + [int(n) for n in states.strip("[]").split()[1:]])]
                scene = dict(scenes[int(scenario)], path=cells)
                animated = re.search(options.replace(".", r"\.") + r"\.animate = true", block) is not None
                # path_anim draws every state of an animated call; any other call starts at its last state.
                for index in range(len(cells)) if animated else [len(cells) - 1]:
                    frames.append((scene, index, unknown if options == "options_tmp" else None))
        media = []
        if frames:
            notes = _familiarization_annotations(block)
            pictures_drawn = [pictures.familiarization_picture(scene, index, shade=isovist, unknown=role,
                                                               annotations=notes if i == len(frames) - 1 else ())
                              for i, (scene, index, role) in enumerate(frames)]
            file = directory / f"screen-{screen:02d}.{'gif' if len(frames) > 1 else 'png'}"
            if len(frames) > 1:
                _save_every_frame(file, pictures_drawn)
            else:
                pictures_drawn[0].save(file)
            media.append(os.path.relpath(file, ROOT))
        place = dict(screen=screen, new_page=new_page)
        if screen in FAMILIARIZATION_DEMO_PICTURES:
            modules += [dict(place, id=f"instruction_{screen:02d}", type="instruction", text=text, media_url=[]),
                        dict(place, id=f"demo_{screen:02d}", type="instruction", text="", media_url=media)]
        else:
            kind = "demo" if screen in FAMILIARIZATION_DEMO_SCREENS else "instruction"
            modules.append(dict(place, id=f"{kind}_{screen:02d}", type="instruction", text=text, media_url=media))
    assert len({module["screen"] for module in modules}) == 26, modules
    sent = [(module, text, media) for module, text, media in instruction_rule.sent_modules(modules) if text or media]
    screens = []
    for index, (module, text, media) in enumerate(sent, 1):
        if module["new_page"]:
            heading = "a new page"
        else:
            # The screen continues the text of the screen before it, which must have been sent.
            assert sent[index - 2][0]["screen"] == module["screen"] - 1, module
            heading = f"added below the text of screen {index - 1}"
        screens.append((f"Screen {index} of {len(sent)}, {heading}:" + (f"\n{text}" if text else ""), media))
    return instruction_rule.marked_text(screens)


def destination(state, action):
    """Return the next model cell for an observed state and movement action."""
    if action == ENTER_HALL_ACTION and state == OFF_GRID_STATE:
        return HALL_ENTRANCE
    return state + MOVE_OFFSETS[action]


def hall_paths(filename):
    """Parse each numbered path in a model script and return its on-grid cell sequence."""
    source = require_source(HALL / filename, "Baker food-hall model paths").read_text()
    source = re.sub(r"^\s*%[^\n]*", "", source, flags=re.M)
    pattern = (r"case (\d+)\s+disp\([^\n]+\n\s*o.action_array=\[([^\]]+)\];"
               r"\s*o.location_array=\[([^\]]+)\];\s*o=o.observe_action\((\d+)\)")
    paths = []
    for number, actions, locations, final in re.findall(pattern, source):
        states = [int(s) for s in locations.split() if s != HALL_MISSING_VALUE]
        moves = [int(a) for a in actions.split() if a != HALL_MISSING_VALUE]
        assert int(number) == len(paths) + 1 and states[0] == OFF_GRID_STATE, number
        assert [destination(s, a) for s, a in zip(states[:-1], moves, strict=True)] == states[1:], number
        paths.append(states[1:] + [destination(states[-1], int(final))])
    return paths


def hall_xy(state):
    """Return zero-based drawing coordinates for a reachable model cell."""
    row, column = divmod(state - 1, HALL_GRID_STRIDE)
    return column, HALL_CORRIDOR_ROW - row if column == NORTH_BRANCH_COLUMN else HALL_CORRIDOR_ROW + row


def cart_queries():
    """Read west/north/east rating-column triplets and return ordered queries and assignments."""
    source = require_source(HALL / "run_motionheuristic.R", "Baker food-hall question mapping").read_text()
    mapping = re.search(r'names\(RawData\)\[1:6\]<-c\(([^)]+)\)', source)[1]
    result = []
    for west, north, east in re.findall(r'"([abc]{3})"', mapping.upper(), re.I):
        config = dict(north=north, west=west, east=east)
        tag = "_".join(f"{s}_{v}" for s, v in config.items())
        words = " ".join(f"{s.title()}: {CARTS[v]} cart." for s, v in config.items())
        filename = HALL_OUT / "configurations" / f"{tag}.png"
        query = dict(tag=tag, prompt="How likely is it that this is the real configuration of the carts?\n"+words,
                     min=HALL_SCALE[0], max=HALL_SCALE[1], low_label="Definitely not", mid_label="Maybe", high_label="Definitely",
                     question_images=[os.path.relpath(filename, ROOT)])
        result.append((query, config))
    assert len(result) == CONFIGURATION_COUNT
    return result


def hall_instructions(introductory):
    """Assemble published sentences for the introductory or main cart-availability condition."""
    story = ["At a certain university food hall, every day at lunchtime three different food carts arrive: an Afghani (A) cart, a Burmese (B) cart, and a Colombian (C) cart.",
             "The food hall contains three rooms, West (W), North (N) and East (E), and on any given day, any cart can be in any room.",
             "Harold, the student shown in the figure, always prefers to eat at cart A over carts B and C, and prefers to eat at cart B over cart C.",
             "Participants were told that the agent preferred A over B, and both A and B over C, and would always search through the environment until he found the highest-preference cart that was open."]
    if introductory:
        story.append("Subjects first completed a familiarization stage, which explained the basic food cart setting, then collected judgements for three introductory scenarios where the food carts were assumed to always be open.")
    else:
        story.append("To add further complexity, carts A and B could be either open or closed, while C was assumed always to be open (so the agent always had at least one available option).")
    story.extend(["Although the cart locations and availabilities (specifying which of the 24 possible worlds applied) were hidden from participants, they were observable to the agent — although only within line of sight.",
                  "Based only on the agent's search behaviour, participants were asked to infer the locations of all three carts."])
    return " ".join(story)


def build_food_hall():
    """Read released cart paths, individual ratings and save task JSON and PNGs."""
    data = require_source(HALL / "Data", "Baker food-hall participant data")
    intro = hall_paths("run_btom_train.m")
    main = hall_paths("run_btom.m")
    assert (len(intro), len(main)) == (INTRO_PATH_COUNT, MAIN_PATH_COUNT)
    analysis = require_source(HALL / "bscv_analysis.m", "Baker food-hall trial order").read_text()
    groups = {}
    for group in ("completes", "incompletes"):
        values, shift = re.search(rf"^{group} = \[([0-9, ]+)\]\+(\d+);", analysis, re.M).groups()
        groups[group] = [int(i) + int(shift) for i in values.split(",")]
    order = [*range(1, INTRO_PATH_COUNT + 1), *groups["completes"], *groups["incompletes"]]
    assert sorted(order) == list(range(1, INTRO_PATH_COUNT + MAIN_PATH_COUNT + 1))
    complete_paths = main[:len(groups["completes"])]
    subjects = {}
    with require_source(data / "carts.csv", "Baker food-hall participant ratings").open() as stream:
        for row in csv.DictReader(stream):
            values = [row[f"w{i}"] for i in range(1, CONFIGURATION_COUNT + 1)]
            subjects.setdefault(int(row["subject"]), []).append([None if v in ("", "NA") else int(v) for v in values])
    assert len(subjects) == HALL_PARTICIPANT_COUNT and all(len(rows) == len(order) for rows in subjects.values())
    (HALL_OUT / "configurations").mkdir(parents=True, exist_ok=True)
    query_pairs = cart_queries()
    queries = [q for q, _ in query_pairs]
    tags = [q["tag"] for q in queries]
    records = []
    layout = dict(corridor=list(range(1, HALL_GRID_STRIDE + 1)), hallways=HALLWAYS, cart_spots=SPOTS, entrance=HALL_ENTRANCE,
                  cell_coordinates={str(s): hall_xy(s) for s in [*range(1, HALL_GRID_STRIDE + 1), *sum(HALLWAYS.values(), [])]})
    for index, path in enumerate(intro + main):
        position = index + 1
        ident = f"scenario-{position:02d}"
        truth = dict(layout, path=path, final_cell=path[-1], introductory=index < len(intro),
                     complete=path in complete_paths)
        picture = pictures.hall_still(truth)
        file = HALL_OUT / f"{ident}.png"
        picture.save(file)
        trial = dict(id=ident, position=position, images=[os.path.relpath(file, ROOT)], truth=truth)
        if truth["introductory"]:
            assert path in main and not (path in complete_paths and path in main[len(complete_paths):]), ident
            trial["instructions"] = hall_instructions(True)
        rows = [subjects[k][order[index]-1] for k in sorted(subjects)]
        ratings = {tag: list(column) for tag, column in zip(tags, zip(*rows), strict=True)}
        records.append(dict(trial=trial, ratings=ratings))
    for query, configuration in query_pairs:
        pictures.hall_configuration(layout, configuration).save(ROOT / query["question_images"][0])
    metadata = dict(task="baker2", instructions=hall_instructions(False), instruction_images=[], queries=queries,
                    reconstruction=dict(pictures="Redrawn after published Figure 2b, with configuration maps after the 2012 Figure 2d.",
                                        questions="Reconstructed wording and query pictures. Original response screen unavailable.",
                                        instructions="Reconstructed from published descriptions in the 2012 and 2017 papers."))
    output = dict(metadata=metadata, participants=[f"p{i:03d}" for i in range(1, len(subjects)+1)], records=records)
    (HALL_OUT / "data.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-mat", action="store_true", help=argparse.SUPPRESS)
    if parser.parse_args().read_mat:
        build()
        build_food_hall()
    else:
        subprocess.run(["uv", "run", "--group", "data-build", "python", "-m", "vlmbtom.commands.build_baker_tasks", "--read-mat"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
