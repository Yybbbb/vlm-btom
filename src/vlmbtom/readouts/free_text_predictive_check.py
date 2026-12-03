"""Component 3 as two ablations, the free-text predictive check: from a reading's state and its agents' moves, the
VLM describes in words what later pictures should show, and each described picture is judged against its
description as a whole.

The state and the moves are the structured predictive check's (structured_predictive_check: the entry roles by the
series rule, described_state), and so are both modes (run_trials): per step (PER_STEP), for each step t -> t + 1, one
prediction from the state at t and the agent entries at pictures t and t + 1, describing picture t + 1, and one
comparison with picture t + 1 alone (step_stimulus); rolled forward (ROLLED_FORWARD), one prediction from the state at
picture 0 and the agent entries at every picture, describing pictures 1 to the last, and one comparison with every
picture, as picture agreement shows them. The prediction request never shows a predicted entry's value at a
predicted picture. A reading needs an entry with an actor only: one whose entries counting as per picture all have
actors is still described.

Prediction: thinking, text only: the instruction text (pictures not shown), then described_state, then the request
for a short description in words of each asked picture (at most DESCRIPTION_WORDS words, asked, not enforced), for a
reader who sees the pictures but not the reading. Each description is a nonempty text for its picture, in order; one
correction. Comparison: thinking: the instruction text, the picture(s) compared and the descriptions numbered by
picture, not the reading; a stated "yes" (the picture matches its description) or "no" per description; one
correction. v is the number of "no", n the number of described pictures, summed over the steps per step. A reading
of a format without an entry with an actor, or whose prediction or comparison fails, gets no result and a recorded
failure (invalid_<check>). A reading whose descriptions the pictures do not match is only down-weighted
(reweighting), never read again.
"""
from ..vlm.client import join
from .bayesian import thinking_json
from .picture_agreement import ANSWERS
from .structured_predictive_check import NO_AGENT_ENTRY, described_state, entry_roles, run_trials

PER_STEP = "free_text_predictive_check_per_step"
ROLLED_FORWARD = "free_text_predictive_check_rolled_forward"
CHECKS = (PER_STEP, ROLLED_FORWARD)
# The longest description asked for, in words.
DESCRIPTION_WORDS = 60
# Thinking tokens and reply room (max_tokens, which on this service bounds the reply after thinking) of each
# prediction and each comparison. A rolled-forward prediction reply holds one description per later picture.
PREDICTION_THINKING_BUDGET = 8000
PREDICTION_REPLY_TOKENS = 12000
COMPARISON_THINKING_BUDGET = 8000
COMPARISON_REPLY_TOKENS = 8256
# After described_state: the request for the descriptions.
DESCRIPTION_REQUEST = """

Predict what {asked} should show, from the state and the agents' entries above and the task's rules in the
instructions, and describe {each} in words: a short description of at most {words} words{per_picture}, for a reader
who sees the {seen} but not the description above.
Return JSON {{"descriptions":[{{"picture":{first},"text":"..."}}]}} with one item {per}."""
# After the pictures compared and their caption: the descriptions, then the task.
COMPARISON = """

Picture t means the picture labelled Frame t. Each picture below is described in words:
{descriptions}

Judge each description against its picture as a whole. Answer "yes" if the picture matches its description and "no"
if it does not.
Return JSON {{"answers":["..."]}} with one answer per description in the descriptions' order."""


def prediction_prompt(prefix, record, candidate, pictures, noun, start, asked):
    """Return the prediction request, text only: the instruction text prefix, the format's objects, frame and
    definitions, the state at picture start and the agent entries at pictures start to the last of asked
    (structured_predictive_check.described_state), and the request for a description of each picture asked."""
    if len(asked) == 1:
        wording = dict(asked=f"picture {asked[0]}", each="it", per_picture="", seen="picture",
                       per=f"for picture {asked[0]}")
    else:
        wording = dict(asked=f"pictures {asked[0]} to {asked[-1]}", each="each", per_picture=" per picture",
                       seen="pictures", per=f"per picture from {asked[0]} to {asked[-1]}, in order")
    request = DESCRIPTION_REQUEST.format(words=DESCRIPTION_WORDS, first=asked[0], **wording)
    return join(prefix, described_state(record, candidate, pictures, noun, start, asked[-1]) + request)


def check_descriptions(reply, asked):
    """Return the descriptions of a reply, one {"picture", "text"} per picture asked, in order, each text stripped.
    Raise ValueError unless each item names its picture and has nonempty text."""
    descriptions = reply["descriptions"]
    if not isinstance(descriptions, list) or len(descriptions) != len(asked):
        raise ValueError(f"expected one description per picture asked, {len(asked)} in all")
    checked = []
    for picture, item in zip(asked, descriptions, strict=True):
        if not isinstance(item, dict) or item.keys() != {"picture", "text"}:
            raise ValueError("each description needs exactly picture and text")
        if type(item["picture"]) is not int or item["picture"] != picture:
            raise ValueError(f"the descriptions must be for pictures {asked[0]} to {asked[-1]} in order")
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError(f"the description of picture {picture} must be nonempty text")
        checked.append(dict(picture=picture, text=item["text"].strip()))
    return checked


def comparison_prompt(prefix, compared, descriptions):
    """Return the comparison request: the instruction text prefix, the pictures of compared (inputs.Stimulus) with
    their caption, and the descriptions numbered by picture. It does not show the reading."""
    listed = "\n".join(f"Picture {item['picture']}: {item['text']}" for item in descriptions)
    return join(prefix, compared.parts, compared.caption + COMPARISON.format(descriptions=listed))


def check_answers(reply, count):
    """Return the stated answers of a reply, one "yes" or "no" per description of count. Raise ValueError otherwise."""
    answers = reply["answers"]
    if not isinstance(answers, list) or len(answers) != count or any(answer not in ANSWERS for answer in answers):
        raise ValueError(f'expected one answer per description ({count}), each "yes" or "no"')
    return answers


def describe_and_compare(client, prefix, record, candidate, shown, noun, start, asked, compared, position):
    """Ask for a description of each picture asked, then whether the pictures compared (inputs.Stimulus) match them,
    at position with request "prediction" and "comparison". Return the descriptions and answers, and the error or
    None."""
    descriptions, error = thinking_json(
        client, prediction_prompt(prefix, record, candidate, shown.frame_count, noun, start, asked), ("descriptions",),
        PREDICTION_THINKING_BUDGET, lambda reply: check_descriptions(reply, asked), "description",
        PREDICTION_REPLY_TOKENS, position=dict(position, request="prediction"))
    if descriptions is None:
        return dict(descriptions=None, answers=None, error=error)
    answers, error = thinking_json(
        client, comparison_prompt(prefix, compared, descriptions), ("answers",), COMPARISON_THINKING_BUDGET,
        lambda reply: check_answers(reply, len(descriptions)), "comparison", COMPARISON_REPLY_TOKENS,
        position=dict(position, request="comparison"))
    return dict(descriptions=descriptions, answers=answers, error=error)


def _not_applicable(record, candidate, pictures):
    agents, _ = entry_roles(record, candidate, pictures)
    return None if agents else NO_AGENT_ENTRY


def check_trials(client, check, ids, headers, stimuli, environments, records, indices, formats, noun, failures,
                 position):
    """Run the free-text predictive check named check (PER_STEP or ROLLED_FORWARD) with
    structured_predictive_check.run_trials. Return one record per trial: by format, each reading's descriptions and
    answers (per step: one item per step) with v (the number of "no") and n (of described pictures), or the reason
    it has none."""
    return run_trials(client, check, check == PER_STEP, describe_and_compare, _not_applicable, ids, headers, stimuli,
                      environments, records, indices, formats, noun, failures, position)
