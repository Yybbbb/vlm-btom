"""Access the converted Baker campus and food-hall experiments, defaulting to development trials."""
import json
from ..config import TASK_ROOT

MIN_PATH_CELLS = 2
PARKING_SPOTS = 2
CUISINES = ("Korean", "Lebanese", "Mexican")


def _read(task, split, allow_heldout):
    if task not in ("baker1", "baker2") or split not in ("dev", "heldout", "all"):
        raise ValueError("Unknown task or split")
    if split != "dev" and not allow_heldout:
        raise ValueError("Held-out access requires allow_heldout=True")
    data = json.loads((TASK_ROOT / task / "data.json").read_text())
    records = [r for r in data["records"] if split in ("all", r["trial"]["split"])]
    return data, records


def load(task, split="dev", allow_heldout=False):
    """Return task metadata, groups and trials for split, gated by allow_heldout."""
    data, records = _read(task, split, allow_heldout)
    metadata = data["metadata"]
    metadata.pop("model_scales", None)  # Older converted files include this unused field.
    queries = metadata["queries"]
    tags = [q["tag"] for q in queries if task == "baker2" or q["tag"].startswith("belief_")]
    prompts = {q["tag"]: q["prompt"].splitlines() for q in queries if q["tag"] in tags}
    questions = {"\n".join(lines[1:-1] if task == "baker1" else lines[:-1]) for lines in prompts.values()}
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
    return dict(metadata, groups=groups, trials=[r["trial"] for r in records])


def human(task, split="dev", allow_heldout=False):
    """Return participant IDs and question ratings for the permitted split."""
    data, records = _read(task, split, allow_heldout)
    return dict(participants=data["participants"], ratings={r["trial"]["id"]: r["ratings"] for r in records})
