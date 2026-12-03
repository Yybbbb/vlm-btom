"""Score participant questions from option probabilities."""


import re

from ..vlm.client import OPTION_ROTATIONS, Picture, TransportFailure, join, ordered_map

# Shared participant-instructions prefix from the readout protocol.
DEFAULT_INTRO = "Participants in a psychology experiment read these instructions:"


PICTURE_NOT_SHOWN = "[picture not shown]"


def header(instructions, introduction=DEFAULT_INTRO, pictures=None):
    """Return introduction and quoted instructions as the shared prompt prefix, a list of text and pictures.

    instructions marks where its pictures go with {{picture N}}. With pictures, picture N appears once,
    in place, and an unknown, repeated or unused picture raises ValueError. Without pictures, each mark
    becomes PICTURE_NOT_SHOWN, which gives the instruction text alone.
    """
    pieces = re.split(r"\{\{picture (\d+)\}\}", instructions)
    if pictures is not None:
        used = [int(index) for index in pieces[1::2]]
        if sorted(used) != list(range(len(pictures))):
            raise ValueError(f"instruction pictures {used} do not match the {len(pictures)} listed")
    prompt = [f'{introduction}\n\n"""\n']
    for i, text in enumerate(pieces):
        if i % 2 == 0:
            prompt.append(text)
        elif pictures is None:
            prompt.append(PICTURE_NOT_SHOWN)
        else:
            prompt.append(Picture(pictures[int(text)], f"Instruction picture {int(text) + 1}"))
    return join(prompt, '\n"""\n\n')


def choices(queries, groups):
    """Yield question text, options, tags and rating scale for ungrouped queries and rows or alternatives defined by groups."""
    grouped = {tag for group in groups for tag in group["tags"]}
    for query in queries:
        if query["tag"] not in grouped:
            options = query.get("options", [query["high_label"], query["low_label"]])
            yield query["prompt"], options, [query["tag"]], (query["min"], query["max"])
    for group in groups:
        tags = group["tags"]
        if group["kind"] == "ratings":
            by_tag = {q["tag"]: q for q in queries}
            for tag in tags:
                query = by_tag[tag]
                prompt = group["question"] + "\n" + group["options"][tag]
                yield prompt, [query["high_label"], query["low_label"]], [tag], (query["min"], query["max"])
            continue
        if group["kind"] != "distribution":
            raise ValueError(f"Unknown question group {group['kind']}")
        yield group["question"], [group["options"][tag] for tag in tags], tags, None


def trial_choices(data, trial):
    """Return the choices of trial as participants saw them: its own queries and groups when it has them
    (a food-truck trial names its student), else the task's."""
    if "queries" in trial:
        return list(choices(trial["queries"], trial["groups"]))
    return list(choices(data["queries"], data.get("groups", [])))


def rate(client, prefix, block, pictures, questions, failures, position):
    """Score questions using client, prefix, input text block and its labelled pictures (or None).

    Question k is asked at position (which names the stage) with question k. Return tag scores. A missing input, a transport failure or an option letter missing from the
    top log probabilities leaves the question's tags missing (None) and records why in failures.
    """
    def score(job):
        """Return tag scores and issues for one numbered question item. Other client errors propagate."""
        number, (question, options, tags, scale) = job
        if block is None:
            return dict.fromkeys(tags), [dict(kind="missing_input", tags=tags, reason="unavailable input")]
        try:
            scores = client.score_options(join(prefix, pictures or [], block + "\n\n" + question), options,
                                          position=dict(position, question=number), rotations=OPTION_ROTATIONS)
        except TransportFailure as error:
            return dict.fromkeys(tags), [dict(kind="transport_failure", tags=tags, reason=str(error))]
        if not scores.covered:
            return dict.fromkeys(tags), [dict(kind="uncovered_options", tags=tags, mass=scores.mass,
                                              missing_options=scores.missing_options,
                                              reason="option letters missing from the top log probabilities; answer missing")]
        if scale:
            minimum, maximum = scale
            return {tags[0]: minimum + (maximum - minimum) * scores.probs[0]}, []
        return dict(zip(tags, scores.probs, strict=True)), []

    result = {}
    for values, issues in ordered_map(client, score, list(enumerate(questions))):
        result.update(values)
        failures.extend(issues)
    return result
