"""Load Wu materials, participant ratings and authored trial scenes."""

import csv
from collections import defaultdict
import ast
from html.parser import HTMLParser
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from ..config import ROOT, SOURCE_ROOT
from .wu_frames import pixels, with_paths

EXAMPLE_FOLDER = (2, "0")
SLIDER_LABEL_COUNT = 3
SLIDER_MIN = 0
SLIDER_MAX = 100


def repo_dir() -> Path:
    """Return the local Wu checkout containing grids and participant stimuli."""
    path = ROOT / Path(
        os.environ.get("WU_REPO", SOURCE_ROOT / "counterfactual_agents")
    ).expanduser()
    if not (path / "model/grids").is_dir():
        raise FileNotFoundError(
            f"Wu et al. repository not found at {path}. Clone "
            "https://github.com/cicl-stanford/counterfactual_agents there or set WU_REPO."
        )
    return path


def parse_grid(text: str) -> dict:
    """Return grid dimensions, walls, goal and box starts from the authors’ grid text.

    Follows GridWorld.read_world in the original code: '|' is a wall on the left
    edge of the cell after it; '_', 'G' and 'X' carry a wall on their lower edge.
    """
    rows = [line for line in text.split("\n") if line != ""]
    # Width comes from the last row, as in the original parser; some other
    # rows carry a trailing space that would otherwise add a seventh column.
    height, width = len(rows), (len(rows[-1]) - 1) // 2 + 1
    walls, boxes, goal = [], [], None
    for row, line in enumerate(rows):
        for column, symbol in enumerate(line):
            if symbol == "|":
                walls.append([[column // 2, row], [column // 2 + 1, row]])
                continue
            if column % 2:
                continue
            cell = [column // 2, row]
            if symbol in "_GX" and row + 1 < height:
                walls.append([cell, [cell[0], row + 1]])
            if symbol in "gG":
                goal = cell
            if symbol in "xX":
                boxes.append(cell)
    return {
        "grid": {"width": width, "height": height},
        "walls": sorted(walls),
        "goal": goal,
        "box_starts": boxes,
    }


# Colours of the player names in the Wu 2 materials.
NAME_COLOURS = {"rgb(255,60,60)": "red", "rgb(0,170,255)": "blue"}
PICTURE_MARK = "{{{{picture {}}}}}"


class _Screen(HTMLParser):
    """Turn one experiment screen into text, marking each picture in place and naming text colours.

    A picture is appended to pictures (paths relative to the checkout) and marked {{picture N}}.
    A coloured name is followed by "(written in red)" or "(written in blue)". Line breaks are kept.
    """

    def __init__(self, folder, pictures, line_break):
        super().__init__(convert_charrefs=True)
        self.folder, self.pictures, self.line_break = folder, pictures, line_break
        self.pieces, self.colours, self.counters = [], [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            if self.pictures is None:
                raise ValueError("unexpected picture in a question or label")
            self.pictures.append(os.path.relpath(self.folder / attrs["src"], ROOT))
            self.pieces.append("\n" + PICTURE_MARK.format(len(self.pictures) - 1) + "\n")
        elif tag == "br":
            self.pieces.append(self.line_break)
        elif tag in ("p", "h2", "div"):
            self.pieces.append("\n")
        elif tag == "ol":
            self.counters.append(0)
        elif tag == "li":
            self.counters[-1] += 1
            self.pieces.append(f"\n{self.counters[-1]}. ")
        elif tag == "span":
            match = re.search(r"color:\s*(rgb\([^)]*\))", attrs.get("style", ""))
            self.colours.append(NAME_COLOURS[match[1].replace(" ", "")] if match else None)

    def handle_endtag(self, tag):
        if tag in ("p", "h2", "ol"):
            self.pieces.append("\n")
        if tag == "ol":
            self.counters.pop()
        elif tag == "span":
            colour = self.colours.pop()
            if colour:
                self.pieces.append(f" (written in {colour})")

    def handle_data(self, data):
        self.pieces.append(data)

    def text(self):
        lines = [" ".join(line.split()) for line in "".join(self.pieces).split("\n")]
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def screen_text(source, folder=None, pictures=None, line_break="\n"):
    """Return the visible text of an HTML screen, with pictures marked in place when pictures is a list."""
    parser = _Screen(folder, pictures, line_break)
    parser.feed(source)
    parser.close()
    return parser.text()


def _javascript(folder, filenames, expression):
    """Evaluate expression after loading filenames within folder and return its JSON value."""
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Install node on PATH to evaluate the experiment instructions")
    script = "\n".join((folder / filename).read_text() for filename in filenames)
    script += f"\nconsole.log(JSON.stringify({expression}));"
    result = subprocess.run([node], input=script, text=True, capture_output=True)
    if result.returncode:
        raise ValueError(f"Text preflight failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def _single(pattern, source):
    """Extract the only JavaScript expression matching pattern in source."""
    matches = re.findall(pattern, source)
    if len(matches) != 1:
        raise ValueError(f"Text preflight failed: expected one match for {pattern}, got {len(matches)}")
    return matches[0]


def _slider(folder, experiment):
    """Return the question and three slider labels as HTML, and the player names of each trial (Wu 2)."""
    source = (folder / "js/infer-intention.js").read_text()
    if experiment == 1:
        question = _single(r"html\s*\+=\s*'(<p>[^']*</p>)'\s*;", source)
        labels = ast.literal_eval(_single(r"slider_labels\s*=\s*(\[[^\]]*\])", source))
        return dict(question=question, labels=labels)
    question = _single(r"html\s*\+=\s*('<p>[^;]*?</p>[^;]*?')\s*;", source)
    labels = _single(r"var\s+slider_labels\s*=\s*(\[[^\]]*\])\s*;", source)
    expression = '(({red_name,blue_name}) => {const trial={red_name,blue_name};return [' + question + ',' + labels + ']})({red_name:"{trial.red_name}",blue_name:"{trial.blue_name}"})'
    paragraph, ends = _javascript(folder, ["js/utils.js"], expression)
    rows = _javascript(folder, ["js/utils.js", "js/trial_info.js"],
                       "trial_info.map(({trial,red_name,blue_name})=>[trial,red_name,blue_name])")
    names = {number: dict(red_name=screen_text(red), blue_name=screen_text(blue)) for number, red, blue in rows}
    return dict(question=paragraph, labels=ends, names=names)


def _question_text(slider, names=None):
    """Return the question and slider labels as text, with the players' names and colours filled in."""
    question, labels = slider["question"], list(slider["labels"])
    for role, name in (names or {}).items():
        key = "{trial." + role + "}"
        question = question.replace(key, name)
        labels = [label.replace(key, name) for label in labels]
    return screen_text(question), [screen_text(label, line_break=" ") for label in labels]


def _instructions(experiment, folder, slider):
    """Return every instruction screen participants saw before the trials, with pictures marked in place.

    The screens are the instruction pages, the example question, the closing page, the comprehension
    questions with their options and the answers that let participants continue, and the start pages.
    """
    pictures = []
    names = "[ex_red_name,ex_blue_name]" if experiment == 2 else "[]"
    pages, last, comprehension, start, example_names = _javascript(folder, ["js/utils.js", "instructions/text.js"], (
        "[instruction_pages,instructions_last,[[comprehension1,options1],[comprehension2,options2],[comprehension3,options3]],"
        f"[start_prompt1,start_prompt2],{names}]"))
    page = (folder / "index.html").read_text()
    preamble = "".join(re.findall(r"'([^']*)'", _single(r"preamble:\s*((?:'[^']*'\s*\+?\s*)+)", page)))
    answers = json.loads(_single(r"data\.responses == '(\{[^']*\})'", page))
    example = _single(r"var instructions_trial = \{[^}]*?trial: '?(\w+)'?,", page)
    screens = [screen_text(source, folder, pictures) for source in pages]
    red, blue = example_names or (None, None)
    question, labels = _question_text(slider, dict(red_name=red, blue_name=blue) if red else None)
    screens.append("Example\n" + PICTURE_MARK.format(len(pictures)) + f"\n{question}\nSlider from \"{labels[0]}\" "
                   f"through \"{labels[1]}\" to \"{labels[2]}\".")
    pictures.append(os.path.relpath(folder / f"trials/{example}/full.gif", ROOT))
    screens.append(screen_text(last, folder, pictures))
    lines = [preamble]
    for number, ((stem, options), answer) in enumerate(zip(comprehension, answers.values(), strict=True), 1):
        lines.append(f"{number}. {screen_text(stem, folder, pictures)}\nOptions: {'; '.join(options)}. "
                     f"Answer that let participants continue: {answer}.")
    screens.append("\n".join(lines))
    screens.extend(screen_text(source, folder, pictures) for source in start)
    return "\n\n".join(screens), pictures


def trials(experiment):
    """Return trial numbers and ordered participant frames for a Wu experiment."""
    folder = repo_dir()
    definitions = json.loads(
        (
            folder
            / f"model/experiments/experiment{experiment}/experiment{experiment}.json"
        ).read_text()
    )
    trial_dir = folder / f"docs/experiment{experiment}/intention/trials"
    numbers = [row["num"] for row in definitions]
    folders = [int(path.name) for path in trial_dir.iterdir() if path.is_dir() and path.name.isdigit() and (experiment, path.name) != EXAMPLE_FOLDER]
    if sorted(numbers) != sorted(folders):
        raise ValueError(f"Trial number mismatch: definitions {numbers}, folders {folders}")
    return [
        dict(
            num=row["num"],
            frames=sorted(
                (
                    folder
                    / f"docs/experiment{experiment}/intention/trials/{row['num']}"
                ).glob("[0-9][0-9].png")
            ),
        )
        for row in sorted(definitions, key=lambda row: row["num"])
    ], definitions


def texts(experiment):
    """Return the full participant instructions with their pictures, and the question and slider for experiment."""
    folder = repo_dir() / f"docs/experiment{experiment}/intention"
    slider = _slider(folder, experiment)
    instructions, pictures = _instructions(experiment, folder, slider)
    if not instructions or len(slider["labels"]) != SLIDER_LABEL_COUNT:
        raise ValueError(f"Text preflight failed for Wu experiment {experiment}")
    return dict(instructions=instructions, instruction_images=pictures, **slider)


def _experiment(task):
    """Return the experiment number of task."""
    if task not in ("wu1", "wu2"):
        raise ValueError(f"Unknown Wu task {task}")
    return int(task[-1])


def load(task):
    """Return task instructions, query and every trial."""
    experiment = _experiment(task)
    displayed = texts(experiment)
    shared_question, (low, middle, high) = _question_text(texts(1) if experiment == 2 else displayed)
    query = dict(tag="intention", prompt=shared_question, min=SLIDER_MIN, max=SLIDER_MAX,
                 low_label=low, mid_label=middle, high_label=high,
                 options=["To help the red player", "To hinder the red player"])
    records, _ = trials(experiment)
    selected = []
    for record in records:
        number = record["num"]
        names = None
        if experiment == 2:
            if number not in displayed["names"] or not all(displayed["names"][number].values()):
                raise ValueError(f"Text preflight failed: missing names for trial {number}")
            names = displayed["names"][number]
        question, ends = _question_text(displayed, names)
        if not record["frames"]:
            raise ValueError(f"Trial {number} has no frames")
        selected.append(dict(id=number, position=number, images=record["frames"],
                             displayed_query=dict(tag="intention", prompt=question, labels=ends)))
    for trial in selected:
        trial["truth"] = truth(task, trial)
    return dict(task=task, instructions=displayed["instructions"], instruction_images=displayed["instruction_images"],
                queries=[query], trials=selected)


def authored_grid(experiment, number):
    path = repo_dir() / f"model/grids/experiment{experiment}/{number}.txt"
    return parse_grid(path.read_text())


def truth(task, trial):
    """Decode trial's authored frames and grid file into the exact scene shown in task."""
    grid = authored_grid(task[-1], trial["id"])
    observations = [pixels(path) for path in trial["images"]]
    frames = [{key: row[key] for key in ("red", "blue", "boxes")} for row in observations]
    scene = with_paths(dict(grid=grid["grid"], goal=grid["goal"], walls=grid["walls"], frames=frames))
    scene["display"] = [{key: row[key] for key in ("boxes", "time_left", "result", "held")} for row in observations]
    return scene


def human(task):
    """Return participant IDs and aligned rating vectors for every trial of task."""
    experiment = _experiment(task)
    by_person = defaultdict(dict)
    numbers = set()
    ratings_path = repo_dir() / f"data/experiment{experiment}/intention/trials.csv"
    with ratings_path.open() as stream:
        for row in csv.DictReader(stream):
            if row["trial"]:
                number = int(row["trial"])
                numbers.add(number)
                by_person[row["workerid"]][number] = float(row["int"])
    people = sorted(by_person)
    return dict(participants=people, ratings={
        number: {"intention": [by_person[person].get(number) for person in people]}
        for number in sorted(numbers)})
