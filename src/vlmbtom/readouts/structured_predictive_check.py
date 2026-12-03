"""Component 3 as two ablations, the structured predictive check: from a reading's state and its agents' moves, the
VLM predicts in the reading's own format what later pictures show, and each predicted value is judged against the
real picture.

A reading's entries fall in three groups, by the project's series rule (situation.is_series: an entry counts as per
picture when it is recorded per picture or, in a trial of several pictures, is a collection with one item per
picture), so a format's groups can differ between its readings:
- agent entries, those with an actor: the moves. The format prompt asks for an actor only on an agent's observed
  action, but validation accepts any listed object, so an entry whose actor is a box is a move too. All of them are
  given, since an agent's move cannot be predicted from physics;
- predicted entries, those without an actor that count as per picture;
- every other entry (without an actor, not per picture: layout, constants), shown whole with the state.
The state at picture t is each predicted entry's value at picture t and every other entry whole.

Per step (PER_STEP): for each step t -> t + 1, one prediction request (the state at t and the agent entries at
pictures t and t + 1, predicting picture t + 1) and one comparison request (picture t + 1 alone with that step's
claims); v and n are summed over the steps. Rolled forward (ROLLED_FORWARD): one prediction request (the state at
picture 0 and the agent entries at every picture, predicting pictures 1 to the last) and one comparison request
(every picture, as picture agreement shows them, with every claim); an early wrong move of the reading makes every
later predicted picture wrong.

Prediction: thinking, text only: the instruction text (pictures not shown), the objects with their recognition cues,
the frame with its description and every entry's definition, the state and the agent entries, then the request. It
never shows a predicted entry's value at a predicted picture. Each predicted value is null (undetermined) or passes
the reading's own value checks (comparison.item_fault); one correction. Comparison: picture agreement's request with
the predicted values as its claims, each per picture ("In picture t, <entry> is <value>."); a stated "yes" or "no"
per claim; one correction. A reading with no predicted entry or no agent entry, or whose prediction or comparison
fails, gets no result and a recorded failure (invalid_<check>). A reading whose predictions the pictures do not
show is only down-weighted (reweighting), never read again.

The free-text predictive check (free_text_predictive_check) reuses the entry roles, the state and the agent entries
(described_state), the per-step picture (step_stimulus) and the scheduling of both modes (run_trials).
"""
import json

from ..representation.format_choice.comparison import item_fault, item_hint
from ..representation.format_choice.situation import is_series
from ..vlm.client import join, ordered_map
from .bayesian import thinking_json
from .inputs import Stimulus
from .picture_agreement import agreement_prompt, check_answers, claims, format_context, recorded_items

PER_STEP = "structured_predictive_check_per_step"
ROLLED_FORWARD = "structured_predictive_check_rolled_forward"
CHECKS = (PER_STEP, ROLLED_FORWARD)
# Thinking tokens and reply room (max_tokens, which on this service bounds the reply after thinking) of each
# prediction and each comparison. The prediction's room is the format proposal's output limit; a rolled-forward reply
# lists every predicted entry at every later picture.
PREDICTION_THINKING_BUDGET = 8000
PREDICTION_REPLY_TOKENS = 12000
COMPARISON_THINKING_BUDGET = 8000
COMPARISON_REPLY_TOKENS = 8256
# After the instruction text, in both predictive checks' prediction requests: the format, the state and the agent
# entries (described_state). The structured check's request follows.
STATE_AND_MOVES = """

A written description of one {noun}, with pictures numbered from 0 to {last}, uses these definitions:
{context}

The state at picture {start} in the description: each entry without an actor recorded per picture or as a collection
with one item per picture, at picture {start}; each other entry without an actor
whole (undetermined or null: the description does not determine it):
{state}

The agents' entries in the description (entries with an actor): each one recorded per picture or as a collection with
one item per picture, at pictures {start} to {end}; each other one whole:
{moves}"""
PREDICTION_REQUEST = """

Predict what {asked} should show, from the state and the agents' entries above and the task's rules in the
instructions: the value of each entry without an actor recorded per picture or as a collection with one item per
picture {at}, as its definition and the coordinate frame give it. Use null for a value they leave undetermined.
Return JSON {template} with one item {per}."""
# Caption of the one picture a per-step comparison shows.
STEP_CAPTION = "The picture labelled Frame {picture} is frame {picture} of one {noun}, with frames numbered from 0."
# The reason a reading of a format without an entry with an actor gets no request.
NO_AGENT_ENTRY = "the format has no entry with an actor"


def entry_roles(record, candidate, pictures):
    """Return the agent entries (with an actor) and the predicted entries (without an actor, counting as per picture:
    situation.is_series) of one reading (record, read into candidate) of a trial of pictures frames."""
    agents = [entry for entry in candidate["entries"] if "actor" in entry]
    predicted = [entry for entry in candidate["entries"]
                 if "actor" not in entry and is_series(entry, record[entry["name"]], pictures)]
    return agents, predicted


def _picture_items(entry, value, pictures):
    """Return the items of value if it counts as per picture with one item per picture, else None."""
    items = recorded_items(entry, value)
    return items if is_series(entry, value, pictures) and items is not None and len(items) == pictures else None


def _shown(value):
    return "undetermined" if value is None else json.dumps(value, ensure_ascii=False)


def state_and_moves(record, candidate, pictures, start, end):
    """Return the lines of the state at picture start and of the agent entries at pictures start to end.

    The state gives each predicted entry's value at start (undetermined unless it has one item per picture) and
    every other entry without an actor whole. An agent entry counting as per picture with one item per picture
    gives its items at start to end; any other agent entry is given whole.
    """
    state, moves = [], []
    for entry in candidate["entries"]:
        name, value = entry["name"], record[entry["name"]]
        items = _picture_items(entry, value, pictures)
        if "actor" in entry:
            if items is None:
                moves.append(f"{name} [action of {entry['actor']}] = {_shown(value)}")
            else:
                moves.append(f"{name} [action of {entry['actor']}], pictures {start} to {end}: "
                             f"{json.dumps(items[start:end + 1], ensure_ascii=False)}")
        elif is_series(entry, value, pictures):
            state.append(f"{name} = {_shown(None if items is None else items[start])}")
        else:
            state.append(f"{name} = {_shown(value)}")
    return state, moves


def described_state(record, candidate, pictures, noun, start, end):
    """Return the text both predictive checks' prediction requests give after the instruction text: the format's
    objects, frame and definitions, the state at picture start and the agent entries at pictures start to end."""
    state, moves = state_and_moves(record, candidate, pictures, start, end)
    names = [entry["name"] for entry in candidate["entries"]]
    return STATE_AND_MOVES.format(noun=noun, last=pictures - 1, context=format_context(candidate, names), start=start,
                                  end=end, state="\n".join(state), moves="\n".join(moves))


def prediction_prompt(prefix, record, candidate, pictures, noun, start, asked):
    """Return the prediction request, text only: the instruction text prefix, the format's objects, frame and
    definitions, the state at picture start and the agent entries at pictures start to the last of asked, and the
    request for the reading's predicted entries' values at the pictures asked (each after start)."""
    _, predicted = entry_roles(record, candidate, pictures)
    template = {"predictions": {entry["name"]: [item_hint(entry)] * len(asked) for entry in predicted}}
    if len(asked) == 1:
        wording = dict(asked=f"picture {asked[0]}", at=f"at picture {asked[0]}",
                       per=f"in each list, for picture {asked[0]}")
    else:
        wording = dict(asked=f"pictures {asked[0]} to {asked[-1]}", at="at each of these pictures",
                       per=f"per picture from {asked[0]} to {asked[-1]} in each list, in order")
    request = PREDICTION_REQUEST.format(template=json.dumps(template, ensure_ascii=False), **wording)
    return join(prefix, described_state(record, candidate, pictures, noun, start, asked[-1]) + request)


def check_predictions(reply, record, candidate, pictures, asked):
    """Return the predicted values of a reply, one list per predicted entry of the reading with one item per picture
    asked, each null or passing the reading's value checks. Raise ValueError otherwise."""
    _, predicted = entry_roles(record, candidate, pictures)
    predictions = reply["predictions"]
    names = [entry["name"] for entry in predicted]
    if not isinstance(predictions, dict) or predictions.keys() != set(names):
        raise ValueError(f"expected predictions for exactly {', '.join(names)}")
    for entry in predicted:
        items = predictions[entry["name"]]
        if not isinstance(items, list) or len(items) != len(asked):
            raise ValueError(f"{entry['name']}: expected one item per picture asked, {len(asked)} in all")
        for picture, item in zip(asked, items, strict=True):
            fault = None if item is None else item_fault(item, entry["item_kind"], entry, candidate)
            if fault:
                raise ValueError(f"{entry['name']} at picture {picture}: {fault}")
    return {name: predictions[name] for name in names}


def predicted_claims(predictions, record, candidate, pictures, asked):
    """Return the claims of the predicted values ("In picture t, <entry> is <value>."; none for null) and the names
    of the entries they come from, as picture_agreement.claims writes an entry recorded per picture: every predicted
    entry counts as per picture, a collection with one item per picture included."""
    _, predicted = entry_roles(record, candidate, pictures)
    values = {}
    for entry in predicted:
        values[entry["name"]] = [None] * pictures
        for picture, item in zip(asked, predictions[entry["name"]], strict=True):
            values[entry["name"]][picture] = item
    per_picture = [dict(entry, kind="per_picture") for entry in predicted]
    return claims(values, dict(candidate, entries=per_picture), pictures)


def step_stimulus(shown, picture, noun):
    """Return the one picture of shown (inputs.Stimulus) a per-step comparison shows, labelled and captioned."""
    return Stimulus([shown.parts[picture]], 1, STEP_CAPTION.format(picture=picture, noun=noun), [], "")


def predict_and_compare(client, prefix, record, candidate, shown, noun, start, asked, compared, position):
    """Ask for the predicted values at the pictures asked, then whether the pictures compared (inputs.Stimulus)
    show them, at position with request "prediction" and "comparison". Return the predictions, claims and answers,
    and the error or None; without a claim, no comparison is asked (no answers)."""
    pictures = shown.frame_count
    predictions, error = thinking_json(
        client, prediction_prompt(prefix, record, candidate, pictures, noun, start, asked), ("predictions",),
        PREDICTION_THINKING_BUDGET, lambda reply: check_predictions(reply, record, candidate, pictures, asked),
        "prediction", PREDICTION_REPLY_TOKENS, position=dict(position, request="prediction"))
    if predictions is None:
        return dict(predictions=None, claims=None, answers=None, error=error)
    listed, named = predicted_claims(predictions, record, candidate, pictures, asked)
    if not listed:
        return dict(predictions=predictions, claims=[], answers=[], error=None)
    answers, error = thinking_json(
        client, agreement_prompt(prefix, compared, candidate, listed, named), ("answers",),
        COMPARISON_THINKING_BUDGET, lambda reply: check_answers(reply, len(listed)), "comparison",
        COMPARISON_REPLY_TOKENS, position=dict(position, request="comparison"))
    return dict(predictions=predictions, claims=listed, answers=answers, error=error)


def _not_applicable(record, candidate, pictures):
    agents, predicted = entry_roles(record, candidate, pictures)
    if not predicted:
        return ("the reading has no entry without an actor recorded per picture or as a collection with one item per "
                "picture")
    if not agents:
        return NO_AGENT_ENTRY
    return None


def check_trials(client, check, ids, headers, stimuli, environments, records, indices, formats, noun, failures,
                 position):
    """Run the structured predictive check named check (PER_STEP or ROLLED_FORWARD) with run_trials. Return one record
    per trial: by format, each reading's predictions, claims and answers (per step: one item per step) with v (the
    number of "no") and n (of answers), or the reason it has none."""
    return run_trials(client, check, check == PER_STEP, predict_and_compare, _not_applicable, ids, headers, stimuli,
                      environments, records, indices, formats, noun, failures, position)


def run_trials(client, check, per_step, ask, not_applicable, ids, headers, stimuli, environments, records, indices,
               formats, noun, failures, position):
    """Run the predictive check named check, per step or rolled forward, on every reading of every trial with an
    environment; the structured and the free-text check both use it. Every trial has several pictures
    (infer_mental_states refuses the checks otherwise).

    Per step, one job per step t -> t + 1 of a reading: from the state at t, ask for picture t + 1 and compare picture
    t + 1 alone (step_stimulus). Rolled forward, one job per reading: from the state at picture 0, ask for every later
    picture and compare every picture. Each job is the stage check at position (the task) with its trial, format,
    reading and, per step, step t. ask(client, prefix, record, candidate, shown, noun, start, asked, compared,
    position) returns one job's record with its answers and error; not_applicable(record, candidate, pictures) the reason a
    reading gets no request, or None. headers hold the instruction text, stimuli the trial's pictures
    (inputs.Stimulus), environments the trial's environment (None without one: its readings are not checked), records
    the reading records by format, indices each reading's index in run_task by format (its position's reading and its
    reading_index in failures), formats the format by name and noun what one trial shows ("animation"). Return one
    record per trial: by format, each reading's job records (per step: one item per step, with the picture asked)
    with v (the number of "no") and n (of answers), or the reason it has none; one failed step leaves the reading
    without a result. Readings without a result are recorded in failures (invalid_<check>).
    """
    readings = [(i, name, j) for i in range(len(ids)) if environments[i] is not None
                for name, found in records[i].items() for j in range(len(found))
                if not_applicable(found[j], formats[i][name], stimuli[i].frame_count) is None]
    jobs = [(i, name, j, t) for i, name, j in readings
            for t in (range(stimuli[i].frame_count - 1) if per_step else [None])]

    def run(job):
        i, name, j, t = job
        shown = stimuli[i]
        if per_step:
            start, asked, compared = t, [t + 1], step_stimulus(shown, t + 1, noun)
        else:
            start, asked, compared = 0, list(range(1, shown.frame_count)), shown
        where = dict(position, stage=check, trial=ids[i], format=name, reading=indices[i][name][j])
        if per_step:
            where["step"] = t
        return ask(client, headers[i], records[i][name][j], formats[i][name], shown, noun, start, asked, compared,
                   where)

    replies = dict(zip(jobs, ordered_map(client, run, jobs), strict=True))
    results = []
    for i, t in enumerate(ids):
        checked = {}
        for name, found in records[i].items():
            checked[name] = []
            for j in range(len(found)):
                if environments[i] is None:
                    checked[name].append(dict(error="the trial has no environment", broken=None, answered=None))
                    continue
                reason = not_applicable(found[j], formats[i][name], stimuli[i].frame_count)
                if reason is not None:
                    result = dict(error=reason)
                elif per_step:
                    parts = [dict(picture=s + 1, **replies[i, name, j, s]) for s in range(stimuli[i].frame_count - 1)]
                    failed = next((step for step in parts if step["error"] is not None), None)
                    if failed is not None:
                        reason = f"step {failed['picture'] - 1} to {failed['picture']}: {failed['error']}"
                    result = dict(steps=parts, error=reason)
                else:
                    result = replies[i, name, j, None]
                    reason, parts = result["error"], [result]
                if reason is not None:
                    failures.append(dict(kind=f"invalid_{check}", trial=t, candidate=name,
                                         reading_index=indices[i][name][j], reason=reason))
                    checked[name].append(dict(result, broken=None, answered=None))
                    continue
                answers = [answer for part in parts for answer in part["answers"]]
                checked[name].append(dict(result, broken=answers.count("no"), answered=len(answers)))
        results.append(dict(id=t, readings=checked))
    return results
