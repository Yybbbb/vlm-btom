"""Split authorization and confirmation audit records."""
from datetime import datetime, timezone
import json
import subprocess

from .config import CHECKOUT, OUTPUT_ROOT


def split_options(task, heldout):
    if not heldout:
        return {}
    if task in ("wu1", "wu2"):
        raise ValueError(f"{task} has no held-out trials")
    if task not in ("aboody1", "aboody2", "baker1"):
        raise ValueError(f"Held-out scoring is unsupported for {task}")
    return dict(split="heldout", allow_heldout=True)


def log_scoring(model, task, command, trials):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=CHECKOUT, text=True).strip()
    record = dict(time=datetime.now(timezone.utc).isoformat(), model=model, task=task,
                  command=command, git_commit=commit, number_of_trials=len(trials))
    with (OUTPUT_ROOT / "heldout_runs.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
