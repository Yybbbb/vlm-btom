"""Prepare trial inputs and collect forced-choice ratings."""

from collections import defaultdict
import math

from ..vlm.client import ordered_map
import numpy as np



def format_quantity(value):
    """Render a scalar quantity as a prompt token, including undefined and infinite values."""
    if value is None:
        return "undefined"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    if math.isinf(value):
        return "infinity" if value > 0 else "-infinity"
    return "%.3g" % value


def quantity_block(row, stimulus):
    """Format row with scalar values and meanings using the task noun stimulus."""
    return f"A program computed these quantities from one {stimulus}:\n" + "\n".join(
        f"- {name} = {format_quantity(value)} ({meaning})" for name, (value, meaning) in row.items()
    )


def frame_input(paths, frame_limit, module):
    """Select evenly spaced stimulus frames and preserve the task's caption."""
    count = len(paths)
    selected = (
        paths
        if count <= frame_limit
        else [
            paths[i]
            for i in np.unique(
                np.rint(np.linspace(0, count - 1, frame_limit)).astype(int)
            )
        ]
    )

    return module.frames_caption(len(selected), count) if selected else None, selected


def inputs(paths, scene, world, candidates, frame_limit, module):
    """Yield frame, scene, and candidate inputs for one trial."""
    caption, selected = frame_input(paths, frame_limit, module)
    yield "frames", caption, selected
    yield "scene_text", module.describe(scene) if world is not None else None, None
    for name, text in candidates.items():
        yield name, text, None


def combined_inputs(candidates, chosen, pictures):
    """Pair stimulus pictures with the chosen text per design from candidates.

    Return frames+design keys mapped to (text, pictures). Unknown names raise KeyError.
    """
    return {f"frames+{design}": (candidates[f"{design}/{name}"] if pictures else None, pictures)
            for design, name in chosen.items()}


def response_screen(text, images, trial):
    """Return text and images with the trial's shared question pictures and caption.

    text is the stimulus description or caption. images contains its stimulus pictures.
    trial supplies shared question_images. Pictures
    on individual queries are omitted because their option text gives the configuration.
    """
    if text is None or not trial.get("question_images"):
        return text, images
    pictures = [*(images or []), *trial["question_images"]]
    subject = "The last picture above" if len(pictures) > 1 else "The picture above"
    return f"{text}\n{subject} is the one participants saw next to the questions.", pictures


def measure_inputs(client, rate, method, prefix, questions, data, trial_inputs, allowed, controls, failures):
    """Rate allowed inputs in trial_inputs, aligned with trials in data.

    Attach shared question pictures to available control inputs. Attribute failures to method and trial. Return input/tool series of rating
    dictionaries keyed by query tag. Request and alignment errors propagate.
    """
    jobs = []
    for trial, blocks in zip(data["trials"], trial_inputs, strict=True):
        for name, (block, images) in blocks.items():
            if name in allowed:
                if name in controls:
                    block, images = response_screen(block, images, trial)
                jobs.append((trial["id"], name, block, images))

    def evaluate(job):
        """Return the series name, ratings and attributed failures for job. Request errors propagate."""
        trial, name, block, images = job
        issues = []
        values = rate(client, prefix, block, images, questions=questions, failures=issues)
        return f"{name}/{method}", values, [dict(issue, trial=trial, input=name, method=method) for issue in issues]

    ratings = defaultdict(list)
    for key, row, issues in ordered_map(client, evaluate, jobs):
        ratings[key].append(row)
        failures.extend(issues)
    return dict(ratings)
