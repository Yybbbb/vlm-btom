"""Read saved representations and publish model-scoped experiment artifacts."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import OUTPUT_ROOT, load_settings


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


def choice_file(folder, design):
    return folder / "representation/choices" / f"{design}.json"


def load_representations(task, source, *, format_candidates, model=None, heldout=False):
    """Load valid format readings, ratings and rejected attempts by trial."""
    folder = run_folder(task, source, model, heldout=heldout) / "representation/format_choice"
    trials = {}
    for name in format_candidates:
        path = folder / f"{name}.json"
        for row in json.loads(path.read_text()):
            trial = trials.setdefault(row["id"], dict(scene=None, texts={}))
            key = f"format_choice/{name}"
            samples = [s for s in row["readings"] if s["record"] is not None]
            trial.setdefault("direct_ratings", {})[key] = [sample.get("rating") for sample in samples]
            trial.setdefault("dropped", {})[key] = [
                dict(seed=s["seed"], faults=s["faults"]) for s in row["readings"] if s["record"] is None
            ]
            if any("weight" in s for s in samples):
                trial.setdefault("weights", {})[key] = [s["weight"] for s in samples]
            trial.setdefault("readings", {})[key] = [
                sample["text"] for sample in samples
            ]
    return trials


def run_folder(task, source, model=None, *, heldout=False):
    """Return the selected model's output path for the task and scene source."""
    if model is None:
        model = load_settings().model
    if not model or Path(model).name != model or model in (".", ".."):
        raise ValueError("Model must be a single folder name")
    folder = OUTPUT_ROOT / "models" / model / task
    if heldout:
        folder /= "heldout"
    if source == "truth":
        folder /= "truth_scenes"
    elif source != "reader":
        raise ValueError(source)
    return folder


def trial_folder(folder, trial_ids):
    """Give each selection a stable directory independent of CLI order."""
    if trial_ids is None:
        return folder
    selection = json.dumps(sorted(set(map(str, trial_ids)))).encode()
    return folder / "subsets" / hashlib.sha256(selection).hexdigest()
