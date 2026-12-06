"""Component 3 as an ablation, picture agreement: each determined value of a reading is a claim judged against the
trial's pictures.

One thinking request per reading: the instruction text (pictures not shown); the pictures the reading was read from,
labelled and captioned as in the reading request (every frame, and the question picture where there is one); the
objects with their recognition cues, the coordinate frame with its description and the definitions of the entries
the claims name; then the numbered claims. Each answer is a stated "yes" (the pictures show the claim) or "no". A
reading whose claims the pictures do not show is only down-weighted (reweighting), never read again.
"""
import json

from vlmbtom.readouts.bayesian import thinking_json
from vlmbtom.representation.format_choice.comparison import valid_item
from vlmbtom.representation.format_choice.proposer import SEQUENCES
from vlmbtom.vlm.client import MAX_OUTPUT_TOKENS, MAX_THINKING_BUDGET, join, ordered_map

# Thinking tokens for each reading's picture-agreement reply: the service's maximum (the reply room after thinking is
# too, MAX_OUTPUT_TOKENS).
PICTURE_AGREEMENT_THINKING_BUDGET = MAX_THINKING_BUDGET
ANSWERS = ("yes", "no")
# After the pictures and their caption: what the claims need, then the claims and the task.
TASK = """

Picture t means the picture labelled Frame t. The claims below come from a written description of these pictures,
which uses these definitions:
{context}

Claims:
{claims}

Judge each claim against the pictures: a claim about picture t against that picture, any other claim against all the
pictures. Answer "yes" if the pictures show what the claim says and "no" if they do not.
Return JSON {{"answers":["..."]}} with one answer per claim in the claims' order."""


def _shown(value):
    return json.dumps(value, ensure_ascii=False)


def recorded_items(entry, value):
    """Return the items of a value recorded as several items (as comparison.validate keeps them), else None."""
    if entry["kind"] not in SEQUENCES or not isinstance(value, list):
        return None
    return None if valid_item(value, entry["item_kind"], entry) else value


def claims(record, candidate, pictures):
    """Return the claims of one reading (record, read into the format candidate) of a trial of pictures frames, and
    the names of the entries they come from, in entry order.

    An entry recorded per picture gives one claim per picture, a collection one per item and a single value one claim
    about the trial; an undetermined value or item gives none. A per-picture value that does not have one item per
    picture gives one claim per item, as a collection does.
    """
    found, named = [], []
    for entry in candidate["entries"]:
        name, value = entry["name"], record[entry["name"]]
        items = recorded_items(entry, value)
        if items is None:
            texts = [] if value is None else [f"{name} is {_shown(value)}."]
        elif entry["kind"] == "per_picture" and len(items) == pictures:
            texts = [f"In picture {t}, {name} is {_shown(item)}." for t, item in enumerate(items) if item is not None]
        else:
            texts = [f"Item {k} of {len(items)} in {name} is {_shown(item)}."
                     for k, item in enumerate(items, 1) if item is not None]
        if texts:
            found += texts
            named.append(name)
    return found, named


def format_context(candidate, named):
    """Return the objects with their recognition cues, the coordinate frame with its description, and the entries
    named with their definitions."""
    lines = ["Objects:", *(f"{obj['name']}: {obj['recognition']}" for obj in candidate.get("objects", []))]
    if "frame" in candidate:
        lines.append("Coordinate frame: " + json.dumps(candidate["frame"], ensure_ascii=False))
    lines.append("Entries:")
    for entry in candidate["entries"]:
        if entry["name"] in named:
            kind = f"{entry['kind']} {entry['item_kind']}" if "item_kind" in entry else entry["kind"]
            coordinates = f" [coordinates: {entry['coordinates']}]" if "coordinates" in entry else ""
            lines.append(f"{entry['name']} ({kind}): {entry['definition']}{coordinates}")
    return "\n".join(lines)


def agreement_prompt(prefix, shown, candidate, listed, named):
    """Return the picture-agreement request: the instruction text prefix, the pictures of shown (inputs.Stimulus)
    with their caption, what the claims need, and the numbered claims listed (from the entries named)."""
    numbered = "\n".join(f"{number}. {claim}" for number, claim in enumerate(listed, 1))
    return join(prefix, shown.parts, shown.caption + TASK.format(context=format_context(candidate, named), claims=numbered))


def check_answers(reply, count):
    """Return the stated answers of a reply, one "yes" or "no" per claim of count. Raise ValueError otherwise."""
    answers = reply["answers"]
    if not isinstance(answers, list) or len(answers) != count or any(answer not in ANSWERS for answer in answers):
        raise ValueError(f'expected one answer per claim ({count}), each "yes" or "no"')
    return answers


def request_agreement(client, prefix, shown, candidate, listed, named, position):
    """Ask whether the pictures show each claim of one reading, at position (task, trial, format and reading).
    Return the answers and an error or None."""
    return thinking_json(client, agreement_prompt(prefix, shown, candidate, listed, named), ("answers",),
                         PICTURE_AGREEMENT_THINKING_BUDGET, lambda reply: check_answers(reply, len(listed)),
                         "picture-agreement", MAX_OUTPUT_TOKENS, position=dict(position, stage="picture_agreement"))


def check_trials(client, ids, headers, stimuli, environments, records, indices, formats, failures, position):
    """Run picture agreement on every reading of every trial with an environment, at position (the task) with each
    trial and reading.

    headers hold the instruction text, stimuli the trial's pictures (inputs.Stimulus), environments the trial's
    environment (None without one: its readings are not checked), records the reading records by format, indices
    each reading's index in run_task by format (its position's reading and its reading_index in failures) and formats
    the format by name. Return one record per trial: by format, each reading's claims and answers with v (the number
    of "no") and n (of answers), or the reason it has none. A reading without a claim needs no request (v = n = 0).
    Readings without answers are recorded in failures (invalid_picture_agreement).
    """
    jobs = [(i, name, j) for i in range(len(ids)) if environments[i] is not None
            for name, found in records[i].items() for j in range(len(found))]

    def check(job):
        i, name, j = job
        listed, named = claims(records[i][name][j], formats[i][name], stimuli[i].frame_count)
        if not listed:
            return listed, ([], None)
        return listed, request_agreement(client, headers[i], stimuli[i], formats[i][name], listed, named,
                                         dict(position, trial=ids[i], format=name, reading=indices[i][name][j]))

    replies = dict(zip(jobs, ordered_map(client, check, jobs), strict=True))
    results = []
    for i, t in enumerate(ids):
        checked = {}
        for name, found in records[i].items():
            checked[name] = []
            for j in range(len(found)):
                if environments[i] is None:
                    checked[name].append(dict(claims=None, answers=None, error="the trial has no environment",
                                              broken=None, answered=None))
                    continue
                listed, (answers, reason) = replies[i, name, j]
                if answers is None:
                    failures.append(dict(kind="invalid_picture_agreement", trial=t, candidate=name,
                                         reading_index=indices[i][name][j], reason=reason))
                    checked[name].append(dict(claims=listed, answers=None, error=reason, broken=None, answered=None))
                    continue
                checked[name].append(dict(claims=listed, answers=answers, error=None, broken=answers.count("no"),
                                          answered=len(answers)))
        results.append(dict(id=t, readings=checked))
    return results
