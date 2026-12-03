"""Component 6 as proposed: the agent's key steps in a reading, each scored from option log-probabilities.

P(a | m, z) is the product over the key steps of the probability that an agent in state m makes the
move it made, among the moves available at that step, given the reading before that step.
"""
import math

import numpy as np

from ..inference import mixture, normalize, posterior
from ..representation.format_choice.situation import before_picture, environment
from ..vlm.client import OPTION_ROTATIONS, TransportFailure, join, ordered_map
from .bayesian import thinking_json

MAX_KEY_STEPS = 3
# Thinking tokens for the key-step reply, as set with the key-step design.
KEY_STEPS_THINKING_BUDGET = 3000
REPLY_KEYS = ("steps", "reveals_action")
SINGLE_PICTURE = "There is one picture, numbered 0. It shows the outcome of one move, so give at most one step, in picture 0."
SEVERAL_PICTURES = ("Pictures are numbered from 0 to {last}. Picture 0 shows the situation before any move, "
                    "so a move first shows in picture 1 or later.")
KEY_STEPS = """

The agent is {agent}. The instructions allow these moves:
{moves}
{pictures}
1. Name at most three key steps: the moves of {agent} that best reveal the mental state of {agent}. For each give
"picture", the number of the picture in which the move first shows; "move", the move made; and "alternatives",
the other listed moves that were possible at that point. Name moves exactly as listed. If the reading does not
show the moves of {agent}, give no steps.
2. In "reveals_action", list the exact names of the objects and entries whose recognition, definition or value
shows a move of {agent} or what it changed, for example a drawn path, an arrow, a route, a choice made or a final
state. An entry recorded per picture counts only if its value at the first picture shows this.
Return JSON {{"steps":[{{"picture":1,"move":"...","alternatives":["..."]}}],"reveals_action":["..."]}}."""
STEP_QUESTION = "\n\nAssume this is true: {state}\n{question}"
NEXT_MOVE = "Which of these is the next move of {agent}?"


def check_reply(reply, candidate, moves, pictures):
    """Return the key steps in picture order and the revealing names. Raise ValueError for an invalid reply.

    pictures is the number of frames in the trial. A single-picture trial has at most one step, in picture 0.
    """
    steps, revealing = reply["steps"], reply["reveals_action"]
    names = {item["name"] for item in (*candidate.get("objects", []), *candidate["entries"])}
    if not isinstance(revealing, list) or not all(isinstance(name, str) for name in revealing):
        raise ValueError("reveals_action must be a list of names")
    unknown = sorted(set(revealing) - names)
    if unknown:
        raise ValueError("reveals_action names no object or entry: " + ", ".join(unknown))
    if not isinstance(steps, list) or len(steps) > (1 if pictures == 1 else MAX_KEY_STEPS):
        raise ValueError(f"expected a list of at most {1 if pictures == 1 else MAX_KEY_STEPS} steps")
    checked = []
    for step in steps:
        if not isinstance(step, dict) or step.keys() != {"picture", "move", "alternatives"}:
            raise ValueError("each step needs exactly picture, move and alternatives")
        picture, move, alternatives = step["picture"], step["move"], step["alternatives"]
        first = 0 if pictures == 1 else 1
        if type(picture) is not int or not first <= picture < pictures:
            raise ValueError(f"picture must be an integer from {first} to {pictures - 1}")
        if move not in moves:
            raise ValueError(f"move must be one of the listed moves, received {move!r}")
        if (not isinstance(alternatives, list) or not alternatives or not all(isinstance(o, str) for o in alternatives)
                or len(set(alternatives)) != len(alternatives) or any(o not in moves or o == move for o in alternatives)):
            raise ValueError("alternatives must be distinct listed moves other than the move made")
        checked.append(dict(picture=picture, move=move,
                            options=[option for option in moves if option == move or option in alternatives]))
    if len({step["picture"] for step in checked}) != len(checked):
        raise ValueError("each step needs its own picture")
    return sorted(checked, key=lambda step: step["picture"]), list(dict.fromkeys(revealing))


def request_steps(client, prefix, text, candidate, agent, moves, pictures, position):
    """Ask for the key steps of one reading text after the instruction text prefix.

    pictures counts the trial's frames. The request is the stage "key_steps" at position (task, trial, format and
    reading). Return (steps, revealing names) and an error or None.
    """
    numbering = SINGLE_PICTURE if pictures == 1 else SEVERAL_PICTURES.format(last=pictures - 1)
    prompt = join(prefix, text + KEY_STEPS.format(
        agent=agent, moves="\n".join(f"- {move}" for move in moves), pictures=numbering))
    return thinking_json(client, prompt, REPLY_KEYS, KEY_STEPS_THINKING_BUDGET,
                         lambda reply: check_reply(reply, candidate, moves, pictures), "key-step",
                         position=dict(position, stage="key_steps"))


def step_question(prefix, situation, state, question):
    """Return the question about one key step: the instruction text prefix, the situation before the step,
    "Assume this is true: <state>" and question (score_options adds the options)."""
    return join(prefix, situation + STEP_QUESTION.format(state=state, question=question))


def situation(record, candidate, stimulus, agent, picture, pictures, revealing):
    """Render the reading before the step in picture. A single picture has only the situation before the move."""
    if pictures == 1:
        return environment(record, candidate, stimulus, agent, revealing, pictures)
    return before_picture(record, candidate, stimulus, picture, pictures, revealing)


def score_reading(client, prefix, reading, states, agent, stimulus, pictures, failures, position):
    """Score each state against each key step of one reading. Return the reading's likelihood record.

    State s against key step k is the stage "key_step_likelihood" at position (task, trial, format and reading)
    with state s and key_step k.

    reading holds weight, record, candidate, and either steps and revealing or the error of its
    key-step reply. The likelihood of a state is the product of the probabilities of the moves made.
    An alternative whose letter is outside the top log probabilities takes the fifth-best returned
    probability, its upper bound, and is recorded as bounded. A reading with an invalid reply or
    without steps, with any answer missing (the move made outside the top log probabilities, or a
    transport failure), or whose likelihood is zero under every state, has no posterior and the
    reason is recorded.
    """
    record = dict(weight=reading["weight"], error=reading["error"], steps=None, revealing=reading["revealing"],
                  likelihood=None, posterior=None, marginal_likelihood=None)
    if reading["error"]:
        failures.append(dict(kind="invalid_key_steps", reason=reading["error"]))
        return record
    steps = [dict(step, situation=situation(reading["record"], reading["candidate"], stimulus, agent,
                                            step["picture"], pictures, reading["revealing"]))
             for step in reading["steps"]]
    record["steps"] = steps
    if not steps:
        failures.append(dict(kind="no_key_steps", reason="the reading shows no move of the agent"))
        return record

    def score(job):
        s, k = job
        step = steps[k]
        question = step_question(prefix, step["situation"], states[s]["state"], NEXT_MOVE.format(agent=agent))
        try:
            return client.score_options(question, step["options"],
                                        position=dict(position, stage="key_step_likelihood", state=s, key_step=k),
                                        rotations=OPTION_ROTATIONS, bound_missing=True), None
        except TransportFailure as error:
            return None, str(error)

    jobs = [(s, k) for s in range(len(states)) for k in range(len(steps))]
    results = iter(ordered_map(client, score, jobs))
    for step in steps:
        step["probabilities"], step["bounded"] = [], []
    missing = 0
    for _ in states:
        for step in steps:
            scores, error = next(results)
            answered = False
            bounded = sorted({name for names in scores.missing_options for name in names}) if scores else []
            if error:
                failures.append(dict(kind="transport_failure", picture=step["picture"], reason=error))
            elif step["move"] in bounded:
                failures.append(dict(kind="uncovered_move", picture=step["picture"], mass=scores.mass,
                                     missing_options=scores.missing_options,
                                     reason="the move made is missing from the top log probabilities; answer missing"))
            else:
                answered = True
                if bounded:
                    failures.append(dict(kind="bounded_alternatives", picture=step["picture"], alternatives=bounded,
                                         reason="alternatives missing from the top log probabilities take the fifth-best probability"))
            step["probabilities"].append(scores.probs[step["options"].index(step["move"])] if answered else None)
            step["bounded"].append(bounded if answered else None)
            missing += not answered
    if missing:
        failures.append(dict(kind="missing_step_answers", count=missing, reason="the reading has no likelihood"))
        return record
    likelihood = [math.prod(step["probabilities"][s] for step in steps) for s in range(len(states))]
    record["likelihood"] = likelihood
    if max(likelihood) == 0:
        failures.append(dict(kind="zero_likelihood", reason="every state gives the moves made probability zero"))
        return record
    priors = [state["prior"] for state in states]
    record.update(posterior=posterior(priors, likelihood).tolist(),
                  marginal_likelihood=float(np.dot(priors, likelihood)))
    return record


def rate(client, prefix, readings, states, agent, stimulus, pictures, failures, position):
    """Score the readings of one format and mix their posteriors with their weights.

    states is one joint group of state records; each reading carries reading_index, its index in run_task, and is
    scored at position (task, trial and format) with that reading, which also names it in failures. Return the model
    list used by Bayes: one group with its reading records, mixed posterior and P(a | R), the weighted mean marginal
    likelihood.
    """
    def score(reading):
        issues = []
        return score_reading(client, prefix, reading, states, agent, stimulus, pictures, issues,
                             dict(position, reading=reading["reading_index"])), issues

    records = []
    for reading, (record, issues) in zip(readings, ordered_map(client, score, readings), strict=True):
        records.append(record)
        failures.extend(dict(issue, reading_index=reading["reading_index"]) for issue in issues)
    return mixed(records)


def mixed(records):
    """Return the model list used by Bayes for one format from its reading records.

    The readings with a posterior and a positive weight are mixed by their renormalized weights; P(a | R) is
    their weighted mean marginal likelihood. Without such a reading the format has no posterior.
    """
    model = dict(readings=records, posterior=None, marginal_likelihood=None)
    usable = [r for r in records if r["posterior"] is not None and r["weight"] > 0]
    if usable:
        weights = normalize([r["weight"] for r in usable])
        model.update(posterior=mixture([r["posterior"] for r in usable], weights).tolist(),
                     marginal_likelihood=float(weights @ [r["marginal_likelihood"] for r in usable]))
    return [model]
