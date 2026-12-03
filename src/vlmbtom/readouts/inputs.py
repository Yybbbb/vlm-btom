"""Prepare trial inputs and collect forced-choice ratings."""

from collections import defaultdict
from typing import NamedTuple

from ..vlm.client import Picture, ordered_map


QUESTION_PICTURE = "Question picture"
QUESTION_PICTURE_NOTE = "The picture labelled Question picture is the one participants saw next to the questions."


class Stimulus(NamedTuple):
    """What participants saw of one trial, labelled for a prompt.

    parts holds every frame in order ("Frame 0", ...), then the question picture. frame_count
    counts the frames only. caption names the frames and the question picture. question_parts and
    question_note give the question picture alone, for requests that show no frames ([] and "" without one).
    """

    parts: list
    frame_count: int
    caption: str | None
    question_parts: list
    question_note: str


def stimulus(trial, module):
    """Return every frame of trial and the picture participants saw next to the questions, labelled."""
    frames = list(trial["images"])
    shown = trial.get("question_images") or []
    if len(shown) > 1:
        raise ValueError("expected at most one question picture per trial")
    question = [Picture(path, QUESTION_PICTURE) for path in shown]
    note = QUESTION_PICTURE_NOTE if shown else ""
    caption = module.frames_caption(len(frames)) if frames else None
    if caption and note:
        caption += "\n" + note
    parts = [Picture(path, f"Frame {i}") for i, path in enumerate(frames)] + question
    return Stimulus(parts, len(frames), caption, question, note)


def with_question(shown, text):
    """Return text with the question-picture note before it, and the question picture to show with it."""
    if not shown.question_note:
        return text, shown.question_parts
    return shown.question_note + "\n\n" + text, shown.question_parts


def measure_inputs(client, rate, method, prefix, trial_questions, data, trial_inputs, allowed, failures, position):
    """Rate allowed inputs in trial_inputs on the questions in trial_questions, both aligned with trials in data.

    Each input is (text, pictures), rated at position (which names the stage) with its trial and input name.
    Attribute failures to method and trial. Return the rating series, named input/method, as lists of rating
    dictionaries keyed by query tag. Request and alignment errors propagate.
    """
    jobs = []
    for trial, questions, blocks in zip(data["trials"], trial_questions, trial_inputs, strict=True):
        for name, (block, pictures) in blocks.items():
            if name in allowed:
                jobs.append((trial["id"], questions, name, block, pictures))

    def evaluate(job):
        """Return the series name, ratings and attributed failures for job. Request errors propagate."""
        trial, questions, name, block, pictures = job
        issues = []
        values = rate(client, prefix, block, pictures, questions=questions, failures=issues,
                      position=dict(position, trial=trial, input=name))
        return f"{name}/{method}", values, [dict(issue, trial=trial, input=name, method=method) for issue in issues]

    ratings = defaultdict(list)
    for key, row, issues in ordered_map(client, evaluate, jobs):
        ratings[key].append(row)
        failures.extend(issues)
    return dict(ratings)
