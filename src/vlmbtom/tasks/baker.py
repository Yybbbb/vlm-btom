"""Access the converted Baker campus and food-hall experiments."""
import json
from ..config import TASK_ROOT

MIN_PATH_CELLS = 2
PARKING_SPOTS = 2
CUISINES = ("Korean", "Lebanese", "Mexican")


def _read(task):
    if task not in ("baker1", "baker2"):
        raise ValueError(f"Unknown task {task}")
    data = json.loads((TASK_ROOT / task / "data.json").read_text())
    # The source analysis leaves out the campus scenarios marked analysis_excluded; so does every run here.
    records = [r for r in data["records"] if not r["trial"]["truth"].get("analysis_excluded")]
    return data, records


def _groups(task, queries):
    """Return the question groups of queries: the belief or configuration distribution, and the campus desires."""
    tags = [q["tag"] for q in queries if task == "baker2" or q["tag"].startswith("belief_")]
    prompts = {q["tag"]: q["prompt"].splitlines() for q in queries if q["tag"] in tags}
    questions = {"\n".join(lines[:-1]) for lines in prompts.values()}
    if len(questions) != 1:
        raise ValueError("distribution alternatives must share a question")
    group = dict(name="belief" if task == "baker1" else "configuration", kind="distribution",
                 tags=tags, question=questions.pop(), options={tag: prompts[tag][-1] for tag in tags})
    groups = [group]
    if task == "baker2":
        group["question"] = "Which configuration of the carts is the real one?"
    else:
        rows = {q["tag"]: q["prompt"].rsplit("\n", 1) for q in queries if q["tag"].startswith("desire_")}
        question, = {parts[0] for parts in rows.values()}
        groups.insert(0, dict(name="desire", kind="ratings", tags=list(rows), question=question,
                              options={tag: parts[1] for tag, parts in rows.items()}))
    return groups


def load(task):
    """Return task metadata, groups and every trial the source analysis keeps.

    A campus trial carries its own queries, worded for its student, and their groups.
    """
    data, records = _read(task)
    metadata = data["metadata"]
    trials = [r["trial"] for r in records]
    for trial in trials:
        if "queries" in trial:
            trial["groups"] = _groups(task, trial["queries"])
    return dict(metadata, groups=_groups(task, metadata["queries"]), trials=trials)


def human(task):
    """Return participant IDs and question ratings for every trial the source analysis keeps."""
    data, records = _read(task)
    return dict(participants=data["participants"], ratings={r["trial"]["id"]: r["ratings"] for r in records})
