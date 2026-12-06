"""Read Wu episodes and record selection and request diagnostics."""

from collections import Counter
from itertools import islice
from shutil import copyfileobj
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ...results import save
from ...tasks.wu_frames import with_paths
from ...vlm.client import MAX_OUTPUT_TOKENS, OPTION_ROTATIONS, VLMClient, ordered_map
from ..sampling import CANDIDATE_READINGS
from . import grid
from . import panel
from . import pointing
from . import tracking
from .scene import invalid_reason

# Wall strips must be more dark than light. Binary option votes require a majority.
WALL_DARKNESS = 0.5
OPTION_MAJORITY = 0.5
# Reply room for the pointer's JSON: the service's maximum.
POINTER_JSON_TOKENS = MAX_OUTPUT_TOKENS


class ReadingRequests:
    """Log requests for one trial using the client's existing message builders.

    A request is asked at position (the task) with the current context: the trial, the stage and its location.
    """

    text = VLMClient.text

    def __init__(self, client, log, number, position):
        """Bind client and log to trial number and position and initialize diagnostic records."""
        self.number = number
        self.client = client
        self.log = log
        self.position = position
        self.context = dict(trial=number)
        self.failures = []
        self.uncovered = 0

    def stage(self, name, **location):
        """Start stage name at location within this trial. Return None."""
        self.context = dict(trial=self.number, stage=name, **location)

    def event(self, **fields):
        """Append fields and the current request context to the log. Return None."""
        print(json.dumps({**self.context, **fields}), file=self.log, flush=True)

    def failure(self, kind, reason, **details):
        """Record failure kind, reason and location details for this trial. Return None."""
        issue = dict(kind=kind, reason=reason, **details)
        self.failures.append(issue)
        self.event(**issue)

    def chat(self, messages, *, position, **params):
        """Send messages with params at position through the supplied client and return its logged reply."""
        stats = self.client.stats
        hits = stats.cache_hits
        seconds = stats.seconds
        reply = self.client.chat(messages, position=position, **params)
        cached, elapsed = (self.client.last_request if isinstance(self.client, VLMClient)
                           else (stats.cache_hits > hits, stats.seconds - seconds))
        self.event(
            reply=reply,
            params=params,
            cached=cached,
            seconds=elapsed,
        )
        return reply

    def read_json(self, prompt, path, **params):
        """Ask prompt about image path with params at the current context. Return parsed JSON and any error."""
        try:
            return VLMClient.json(self, prompt, image=path, position=dict(self.position, **self.context), **params), None
        except ValueError as error:
            return None, str(error)

    def score(self, prompt, options, crop):
        """Return probabilities for prompt and options on crop, averaged over both orders."""
        scores = VLMClient.score_options(self, prompt, options, image=crop, position=dict(self.position, **self.context),
                                         rotations=OPTION_ROTATIONS)
        self.uncovered += int(not scores.covered)
        self.event(option_mass=scores.mass, covered=scores.covered)
        return scores.probs


def _candidate(requests, path, dimensions, walls, patches, seed):
    """Read path with requests in their current context, sent with seed. Return the scene and pointer pair,
    reconstruction error and rejection reason after tracking patches and checking movement within dimensions and walls.
    """
    pointer, reason = requests.read_json(
        pointing.prompt(dimensions), path, max_tokens=POINTER_JSON_TOKENS, seed=seed
    )
    reason = reason or pointing.validate(pointer, dimensions)
    if reason:
        return None, None, reason
    scene, error, reason = tracking.track_objects(
        pointing.initial_scene(pointer, dimensions), walls, patches
    )
    if reason:
        return None, error, reason
    try:
        scene = with_paths(scene)
    except ValueError as problem:
        return None, error, str(problem)
    reason = invalid_reason(scene, len(patches))
    return (scene, pointer), error, reason


def _colour_check(requests, pointer, patches, width, crop):
    """Check pointer player cells in first-frame patches of grid width using requests and crop.
    Return whether both expected colours win their binary votes.
    """
    passed = True
    for index, player in enumerate(("red", "blue")):
        requests.context["player"] = player
        column, row = pointer[player]
        cell = patches[0, row * width + column]
        panel.save_crop(Image.fromarray(np.rint(cell * 255).astype(np.uint8)), crop)
        probabilities = requests.score(
            "What colour is the player in this image?", ["red", "blue"], crop
        )
        if probabilities[index] <= OPTION_MAJORITY:
            passed = False
            requests.failure(
                "colour_check",
                f"{player} probability {probabilities[index]} did not exceed half",
                player=player,
            )
    return passed


def _select_candidate(requests, path, dimensions, walls, patches):
    """Use requests on first image path to rank readings of patches within dimensions and walls, candidate k sent with
    seed k as on the main model. Return the indexed best candidate, its error and any reason all candidates failed.
    """
    best_error = float("inf")
    best = None
    reasons = []
    for index in range(CANDIDATE_READINGS):
        requests.stage("pointer", frame=0, index=index)
        candidate, error, reason = _candidate(
            requests, path, dimensions, walls, patches, index
        )
        if reason:
            requests.failure("rejected_candidate", reason, index=index)
            reasons.append(reason)
        elif error < best_error:
            best_error = error
            best = index, candidate
    if best is None:
        return None, None, "; ".join(dict.fromkeys(reasons))
    return best, best_error, None


def _positions(requests, paths, crop):
    """Read images at paths using requests and scratch crop. Return geometry, boundaries,
    colour verdict and the reason if no candidate survives.
    """
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    if not images:
        return None, None, None, "no frames"
    lines = grid.trimmed_lines(images[0])
    dimensions = grid.lines_grid(lines)
    if not dimensions:
        return None, lines, None, "no grid"
    walls = sorted(
        edge for edge, score in grid.edge_scores(images[0], lines).items() if score > WALL_DARKNESS
    )
    patches = grid.patches(images, lines)
    best, best_error, reason = _select_candidate(requests, paths[0], dimensions, walls, patches)
    if reason:
        return None, lines, None, reason
    index, (scene, pointer) = best
    requests.stage("colour", index=index)
    passed = _colour_check(requests, pointer, patches, dimensions["width"], crop)
    requests.event(selection=index, error=best_error, colour_passed=passed)
    return scene, lines, passed, None


def _held_boxes(requests, scene, lines, paths, crop, display):
    """Score scene box cells bounded by lines in image paths using requests and scratch crop.
    Append held coordinates to display in place and return None.
    """
    for index, (path, positions) in enumerate(zip(paths, scene["frames"], strict=True)):
        with Image.open(path) as image:
            for box, cell in enumerate(positions["boxes"]):
                requests.stage("held_box", frame=index, box=box, cell=cell)
                panel.save_crop(image.crop(panel.rectangle(lines, cell)), crop)
                if requests.score(panel.HELD_BOX, ["Yes", "No"], crop)[0] > OPTION_MAJORITY:
                    display[index]["held"].append(cell)


def _read_trial(requests, paths, crop):
    """Use requests and scratch crop to read ordered image paths. Return a runner episode."""
    scene, lines, colour_passed, reason = _positions(requests, paths, crop)
    display = []
    for index, path in enumerate(paths):
        requests.stage("panel", frame=index)
        fields, problem = panel.read_panel(requests, path)
        display.append(fields)
        if problem:
            requests.failure("panel_reply", problem, frame=index)
    if scene:
        _held_boxes(requests, scene, lines, paths, crop, display)
    problems = [issue["reason"] for issue in requests.failures if issue["kind"] == "panel_reply"]
    if reason:
        problems.append(reason)
    elif any(len(row["held"]) > 1 for row in display):
        problems.append("multiple held boxes")
    if display and not display[-1]["result"]:
        problems.append("missing terminal result")
    if problems:
        requests.failure("unusable_trial", "; ".join(dict.fromkeys(problems)))
    return dict(
        scene=scene,
        no_scene_reason=reason,
        frames=display,
        colour_passed=colour_passed,
        invalid_reason=None,
        uncovered_calls=requests.uncovered,
        failures=requests.failures,
    )


def read_trials(client, trials, out_dir, position):
    """Read trials in order with client, asking at position (the task). Checkpoint episodes and failure counts under
    out_dir and return episodes keyed by trial number.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = {}
    counts = Counter()
    with (
        (out_dir / "reading_log.jsonl").open("w") as log,
        TemporaryDirectory(dir=out_dir) as scratch,
    ):
        def read(trial):
            """Read trial into a private scratch directory and return its episode and log path. Reader errors propagate."""
            number = trial["num"]
            directory = Path(scratch) / str(number)
            directory.mkdir()
            path = directory / "requests.jsonl"
            with path.open("w") as stream:
                requests = ReadingRequests(client, stream, number, position)
                episode = _read_trial(requests, trial["frames"], directory / "crop.png")
            return number, episode, path

        width = client.settings.concurrency if isinstance(client, VLMClient) else 1
        remaining = iter(trials)
        seen = set()
        while batch := list(islice(remaining, width)):
            for trial in batch:
                number = trial["num"]
                if number in seen:
                    raise ValueError(f"Duplicate trial {number}")
                seen.add(number)
            for number, episode, path in ordered_map(client, read, batch):
                with path.open() as stream:
                    copyfileobj(stream, log)
                log.flush()
                episodes[number] = episode
                counts.update(issue["kind"] for issue in episode["failures"])
                save(out_dir / "episodes.json", episodes)
                save(out_dir / "summary.json", dict(trials=len(episodes), failures=counts))
    if not episodes:
        save(out_dir / "episodes.json", {})
        save(out_dir / "summary.json", dict(trials=0, failures={}))
    return episodes
