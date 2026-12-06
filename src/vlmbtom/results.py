"""Read saved representations and publish model-scoped experiment artifacts."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import OUTPUT_ROOT, load_settings, thinking_setting


def _encode(value):
    """Return a JSON-serializable copy of value, spelling out signed infinities."""
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    if isinstance(value, float) and math.isinf(value):
        return "infinity" if value > 0 else "-infinity"
    return value


def save(path, data):
    """Atomically write data to path as JSON, preserving signed infinities. Return None."""
    content = json.dumps(_encode(data), indent=2, allow_nan=False) + "\n"
    save_text(path, content)


def save_text(path, content):
    """Publish complete text by replacing the destination after closing its sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False, mode="w")
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def rating_agreement_file(folder):
    """Return the per-trial rating-agreement format choices of a run folder (an ablation of component 0)."""
    return folder / "representation/format_choice_rating_agreement.json"


def load_representations(folder, *, format_candidates):
    """Load valid format readings, their records, their reading indices and formats, and rejected attempts by trial
    from a run folder.

    A reading's index is its own in run_task (0 to k - 1, counting dropped readings), as in its requests' positions.
    """
    representation = folder / "representation"
    folder = representation / "format_choice"
    formats = {row["id"]: row["candidates"]
               for row in json.loads((representation / "format_choice.json").read_text())["trials"]}
    trials = {}
    for name in format_candidates:
        path = folder / f"{name}.json"
        for row in json.loads(path.read_text()):
            trial = trials.setdefault(row["id"], {})
            key = f"format_choice/{name}"
            samples = [s for s in row["readings"] if s["record"] is not None]
            trial.setdefault("dropped", {})[key] = [
                dict(reading=reading, faults=s["faults"]) for reading, s in enumerate(row["readings"])
                if s["record"] is None
            ]
            trial.setdefault("readings", {})[key] = [
                sample["text"] for sample in samples
            ]
            trial.setdefault("records", {})[key] = [sample["record"] for sample in samples]
            trial.setdefault("reading_indices", {})[key] = [
                reading for reading, s in enumerate(row["readings"]) if s["record"] is not None
            ]
            if name in formats[row["id"]]:
                trial.setdefault("formats", {})[key] = formats[row["id"]][name]
    return trials


# Runs with the global thinking switch on are kept apart from runs with it off.
THINKING_SUFFIX = "-thinking"


def run_folder(task, model=None):
    """Return the selected model's output path for the task: outputs/models/<model>/<task>/, or
    outputs/models/<model>-thinking/<task>/ with the global thinking switch (VLM_THINKING=1) on."""
    if model is None:
        model = load_settings().model
    if not model or Path(model).name != model or model in (".", ".."):
        raise ValueError("Model must be a single folder name")
    return OUTPUT_ROOT / "models" / (model + THINKING_SUFFIX if thinking_setting() else model) / task


def trial_folder(folder, trial_ids):
    """Give each selection a stable directory independent of CLI order."""
    if trial_ids is None:
        return folder
    selection = json.dumps(sorted(set(map(str, trial_ids)))).encode()
    return folder / "subsets" / hashlib.sha256(selection).hexdigest()
