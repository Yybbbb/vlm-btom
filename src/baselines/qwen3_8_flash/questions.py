"""The trials and their requests: the written request (every item of a trial) and the two-option letter request (one
item between the two ends of its scale)."""
from vlmbtom.commands.run_task import TASKS, instruction_header
from vlmbtom.readouts.inputs import stimulus
from vlmbtom.vlm.client import join

from ..common import ANSWER, QUESTIONS, layout
from .settings import PILOT_TRIALS

LETTERS = "AB"
LETTER_ENDING = "\n{listing}\nAnswer with a single letter."


def binary_items(queries, groups):
    """Return (tag, question, high-end label, low-end label, scale) for every item, ungrouped queries first, then each
    group's options under the group's question (as the package's forced_choice.choices words a ratings group)."""
    by_tag = {q["tag"]: q for q in queries}
    grouped = {tag for group in groups for tag in group["tags"]}
    items = [(q["tag"], q["prompt"], q["high_label"], q["low_label"], (q["min"], q["max"]))
             for q in queries if q["tag"] not in grouped]
    for group in groups:
        for tag in group["tags"]:
            q = by_tag[tag]
            items.append((tag, group["question"] + "\n" + group["options"][tag], q["high_label"], q["low_label"],
                          (q["min"], q["max"])))
    return items


def normalize_groups(values, queries, groups, notes):
    """Normalize every distribution group like the human means (minus the scale minimum, divided by the group's sum);
    a group whose sum is 0 becomes uniform, noted in notes."""
    minimum = {q["tag"]: q["min"] for q in queries}
    for group in groups:
        if group.get("kind", "distribution") != "distribution":
            continue
        shifted = {tag: values[tag] - minimum[tag] for tag in group["tags"]}
        total = sum(shifted.values())
        for tag in group["tags"]:
            values[tag] = shifted[tag] / total if total > 0 else 1 / len(group["tags"])
        if total <= 0:
            notes.append(f"group {group['tags']} rated all at the minimum: uniform")
    return values


def prepare(task, trial_ids=None):
    config = TASKS[task]
    data = config.loader.load(task)
    if trial_ids is not None:
        wanted = {str(i) for i in trial_ids}
        unknown = wanted - {str(t["id"]) for t in data["trials"]}
        if unknown:
            raise SystemExit(f"{task}: unknown trial IDs {sorted(unknown)}")
        data = {**data, "trials": [t for t in data["trials"] if str(t["id"]) in wanted]}
    return config, data, instruction_header(data, config.introduction, with_pictures=True)


def pilot_ids(task):
    trials = TASKS[task].loader.load(task)["trials"]
    step = len(trials) / PILOT_TRIALS
    return [str(trials[int(i * step)]["id"]) for i in range(PILOT_TRIALS)]


def shown_for(config, trial):
    shown = stimulus(trial, config.representation)
    if shown.caption is None:
        raise ValueError(f"trial {trial['id']} has no frames")
    return shown


def written_request(prefix, shown, queries, groups, run):
    text, order = layout(queries, groups, run)
    return join(prefix, shown.parts, shown.caption + QUESTIONS.format(items=text) + ANSWER), order


def letter_request(prefix, shown, question, options):
    listing = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
    return join(prefix, shown.parts, shown.caption + "\n\n" + question + LETTER_ENDING.format(listing=listing))
