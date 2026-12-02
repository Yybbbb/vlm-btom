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
from ..config import ROOT, SOURCE_ROOT, require_source
from . import instruction_rule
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


class _Screen(HTMLParser):
    """Turn one experiment screen into text, collecting its pictures and naming text colours.

    A picture is appended to pictures (paths relative to the checkout). A coloured name is followed by
    "(written in red)" or "(written in blue)". Line breaks are kept.
    """

    def __init__(self, folder, pictures, line_break):
        super().__init__(convert_charrefs=True)
        self.folder, self.pictures, self.line_break = folder, pictures, line_break
        self.pieces, self.colours = [], []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "img":
            if self.pictures is None:
                raise ValueError("unexpected picture in a question or label")
            self.pictures.append(os.path.relpath(self.folder / attrs["src"], ROOT))
        elif tag == "br":
            self.pieces.append(self.line_break)
        elif tag in ("p", "h2", "div"):
            self.pieces.append("\n")
        elif tag == "span":
            match = re.search(r"color:\s*(rgb\([^)]*\))", attrs.get("style", ""))
            self.colours.append(NAME_COLOURS[match[1].replace(" ", "")] if match else None)

    def handle_endtag(self, tag):
        if tag in ("p", "h2"):
            self.pieces.append("\n")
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
    """Return the visible text of an HTML screen, appending its pictures to pictures when that is a list."""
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


def _instructions(folder):
    """Return the instruction text that CogGym's rule sends, with each page's pictures marked after its text, and
    the pictures (instruction_rule).

    The pages of instruction_pages and the closing page are CogGym modules. A page showing a frame of the
    example trial (trials/E in Wu 1, trials/0 in Wu 2) belongs to the narrated example walk-through and is a
    demo module, left out; the others are instruction modules. The comprehension questions and the start pages
    are not read. Every picture sent must exist.
    """
    pages, last = _javascript(folder, ["js/utils.js", "instructions/text.js"], "[instruction_pages,instructions_last]")
    trial_frames = Path(os.path.relpath(folder / "trials", ROOT))
    modules, counts = [], defaultdict(int)
    for source in [*pages, last]:
        pictures = []
        text = screen_text(source, folder, pictures)
        kind = "demo" if any(Path(picture).is_relative_to(trial_frames) for picture in pictures) else "instruction"
        counts[kind] += 1
        modules.append(dict(id=f"{kind}_{counts[kind]:02d}", type="instruction", text=text, media_url=pictures))
    sent = instruction_rule.sent_modules(modules)
    for _, _, media in sent:
        for picture in media:
            require_source(ROOT / picture, "Wu instruction picture")
    return instruction_rule.marked_text((text, media) for _, text, media in sent)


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
    """Return the participant instructions with their pictures, and the question and slider for experiment."""
    folder = repo_dir() / f"docs/experiment{experiment}/intention"
    slider = _slider(folder, experiment)
    instructions, pictures = _instructions(folder)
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
    # The answer options are the slider's end labels, help first: its probability maps to 100.
    query = dict(tag="intention", prompt=shared_question, min=SLIDER_MIN, max=SLIDER_MAX,
                 low_label=low, mid_label=middle, high_label=high, options=[high, low])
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
