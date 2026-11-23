"""Load Wu materials, participant ratings and authored trial scenes."""

import csv
from collections import defaultdict
import ast
import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from ..config import ROOT, SOURCE_ROOT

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


def paragraphs(source):
    """Return visible paragraph text from HTML source, stopping at the first break in each paragraph."""
    pieces = re.findall(r"<p\b[^>]*>(.*?)(?:</p>|(?=<p\b)|$)", source, re.S | re.I)
    return " ".join(
        filter(
            None,
            [
                " ".join(
                    html.unescape(
                        re.sub(r"<[^>]+>", "", re.split(r"<br", p, maxsplit=1)[0])
                    ).split()
                )
                for p in pieces
            ],
        )
    )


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
    """Return the question, three slider labels and any named roles from folder for experiment."""
    source = (folder / "js/infer-intention.js").read_text()
    if experiment == 1:
        question = _single(r"html\s*\+=\s*'(<p>[^']*</p>)'\s*;", source)
        expression = _single(r"slider_labels\s*=\s*(\[[^\]]*\])", source)
        labels = ast.literal_eval(expression)
        return dict(question=paragraphs(question), labels=[" ".join(label.replace("<br>", " ").split()) for label in labels])
    question = _single(r"html\s*\+=\s*('<p>[^;]*?</p>[^;]*?')\s*;", source)
    labels = _single(r"var\s+slider_labels\s*=\s*(\[[^\]]*\])\s*;", source)
    expression = '(({red_name,blue_name}) => {const trial={red_name,blue_name};return [' + question + ',' + labels + ']})({red_name:"{trial.red_name}",blue_name:"{trial.blue_name}"})'
    paragraph, ends = _javascript(folder, ["js/utils.js"], expression)
    rows = _javascript(folder, ["js/utils.js", "js/trial_info.js"],
                       "trial_info.map(({trial,red_name,blue_name})=>[trial,red_name,blue_name])")
    def plain(name):
        """Return name without HTML markup or entities."""
        return html.unescape(re.sub(r"<[^>]+>", "", name)).strip()
    names = {number: dict(red_name=plain(red), blue_name=plain(blue)) for number, red, blue in rows}
    return dict(question=paragraphs(paragraph), names=names,
                labels=[" ".join(html.unescape(re.sub(r"<[^>]+>", " ", label)).split()) for label in ends])


def _extract_texts(experiment):
    """Return instructions and response-screen text extracted from experiment's JavaScript."""
    folder = repo_dir() / f"docs/experiment{experiment}/intention"
    pages, last = _javascript(folder, ["js/utils.js", "instructions/text.js"], "[instruction_pages,instructions_last]")
    head = []
    for page in pages:
        if "<h2" in page:
            break
        paragraph = paragraphs(page)
        if paragraph and not paragraph.startswith("Here is an example"):
            head.append(paragraph)
    return dict(head=" ".join(head), tail=paragraphs(last), **_slider(folder, experiment))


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
    """Return validated participant instructions and slider text for experiment."""
    result = _extract_texts(experiment)
    labels = result["labels"]
    if not all(result[key] for key in ("head", "tail", "question")) or not labels or len(labels) != SLIDER_LABEL_COUNT or not all(labels):
        raise ValueError(f"Text preflight failed for Wu experiment {experiment}: {result}")
    return result


def _experiment(task, split, allow_heldout):
    """Return the number for task after checking split and allow_heldout."""
    if task not in ("wu1", "wu2") or split not in ("dev", "all", "heldout"):
        raise ValueError("Unknown Wu task or split")
    if split != "dev" and not allow_heldout:
        raise ValueError("Held-out access requires allow_heldout=True")
    return int(task[-1])


def load(task, split="dev", allow_heldout=False):
    """Return task instructions, query and trials for split subject to allow_heldout."""
    experiment = _experiment(task, split, allow_heldout)
    displayed = texts(experiment)
    shared = texts(1) if experiment == 2 else displayed
    low, middle, high = shared["labels"]
    query = dict(tag="intention", prompt=shared["question"], min=SLIDER_MIN, max=SLIDER_MAX,
                 low_label=low, mid_label=middle, high_label=high,
                 options=["To help the red player", "To hinder the red player"])
    records, definitions = trials(experiment)
    labels = {row["num"]: row["blue_intention"] for row in definitions}
    selected = []
    for record in records if split != "heldout" else []:
        number = record["num"]
        question = displayed["question"]
        ends = displayed["labels"]
        if experiment == 2:
            if number not in displayed["names"] or not all(displayed["names"][number].values()):
                raise ValueError(f"Text preflight failed: missing names for trial {number}")
            names = displayed["names"][number]
            for role, name in names.items():
                key = "{trial." + role + "}"
                question = question.replace(key, name)
                ends = [label.replace(key, name) for label in ends]
        if not record["frames"]:
            raise ValueError(f"Trial {number} has no frames")
        selected.append(dict(id=number, position=number, split="dev", images=record["frames"],
                             designed_label=labels[number], displayed_query=dict(tag="intention", prompt=question, labels=ends)))
    for trial in selected:
        trial["truth"] = truth(task, trial)
    return dict(task=task, instructions=displayed["head"] + " " + displayed["tail"],
                queries=[query], trials=selected)


def authored_grid(experiment, number):
    path = repo_dir() / f"model/grids/experiment{experiment}/{number}.txt"
    return parse_grid(path.read_text())


def truth(task, trial):
    """Decode trial's authored frames and grid file into the exact scene shown in task."""
    from ..scene_reading.wu.pixel_check import pixels
    from ..scene_reading.wu.scene import with_paths

    grid = authored_grid(task[-1], trial["id"])
    observations = [pixels(path) for path in trial["images"]]
    frames = [{key: row[key] for key in ("red", "blue", "boxes")} for row in observations]
    scene = with_paths(dict(grid=grid["grid"], goal=grid["goal"], walls=grid["walls"], frames=frames))
    scene["display"] = [{key: row[key] for key in ("boxes", "time_left", "result", "held")} for row in observations]
    return scene


def human(task, split="dev", allow_heldout=False):
    """Return participant IDs and aligned rating vectors for task and split, checking allow_heldout."""
    experiment = _experiment(task, split, allow_heldout)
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
        for number in sorted(numbers) if split != "heldout"})
