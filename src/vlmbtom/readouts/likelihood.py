"""Component 6: P(a | m, z), one yes/no option question per state and reading, and the readings' posteriors.

Each state and each reading has its own request, text only: the instruction text (no pictures), the whole reading
and QUESTION, which assumes the state and asks whether the agent would act as described. Thinking off, one output
token; the letters of OPTIONS are read in both orders (OPTION_ROTATIONS) and normalized between the two, and the
mean P(Yes) is the state's likelihood. The same question is asked about the whole behaviour in every task. A state
answered by neither letter (a letter outside the top log probabilities) or a transport failure leaves the reading
without a likelihood, and the reason is recorded.

The joint written likelihood (joint_percent, rate_joint): one request per reading lists every state; the VLM first
writes what the agent did and what it could have done instead, then, for each state on its own, the chance in percent
(1-99) that an agent in that state would act as described rather than as the alternatives. A reading that does not
show the behaviour (shows_behaviour false) gets no likelihood. Thinking follows the global switch.

The five named levels (verbal_levels), all states judged together in one thinking request per reading, are kept as
the control of this component (the original version's method; levels map to LEVEL_VALUES).

Each reading is a dict of weight, text and index, its index in run_task (counting dropped readings); the rate functions
ask about it at position (task, trial, format and likelihood method) with reading index, which also names it in
failures (reading_index).
"""
import hashlib
import json
import math
import random

import numpy as np

from ..inference import mixture, normalize, posterior
from ..vlm.client import OPTION_ROTATIONS, TransportFailure, join, ordered_map
from .bayesian import thinking_json

QUESTION = "\n\nSuppose this is true of {agent}: {state}\nIf so, would {agent} act as described above?"
OPTIONS = ("Yes", "No")
UNCOVERED = "option letters missing from the top log probabilities; answer missing"

# The control: five named levels for all states at once, as before.
LEVEL_VALUES = {
    "very unlikely": 0.05,
    "unlikely": 0.25,
    "as likely as not": 0.50,
    "likely": 0.75,
    "very likely": 0.95,
}
VERBAL_THINKING_BUDGET = 3000
REASON_ABOUT_BEHAVIOUR = (
    "In your thinking, make one brief comparison grounded in the reading. Identify the observed behaviour of {agent}, "
    "trace its consequence, and compare it with a feasible alternative. Use only the observations needed for this "
    "comparison. If a consequence is uncertain, carry that uncertainty into the judgment."
)
VERBAL = (
    "\n\nConsider each of these mental states of {agent} in turn, assuming it is true for that judgment:\n{states}\n"
    + REASON_ABOUT_BEHAVIOUR +
    "\nUse that same comparison for each state independently. How likely would the observed behaviour be if that "
    "state were true? The likelihoods across states need not sum to one. Return one JSON object mapping each listed "
    "state ID to exactly one of these levels: " + ", ".join(LEVEL_VALUES) + "."
)


def reading_record(weight, likelihood, priors, **details):
    """Return a reading's record: its weight, likelihood per state, posterior and Σ_m P(m) P(a | m, z).

    likelihood is None for a reading without one; a likelihood that is zero for every state gives no posterior.
    """
    record = dict(weight=float(weight), likelihood=likelihood, posterior=None, marginal_likelihood=None, **details)
    if likelihood is not None and max(likelihood) > 0:
        record.update(posterior=posterior(priors, likelihood).tolist(),
                      marginal_likelihood=float(np.dot(priors, likelihood)))
    return record


def ask(client, header, text, state, agent, position):
    """Return P(Yes) for one state and reading text, asked at position (which names the stage and state), or None and
    the reason."""
    question = join(header, text + QUESTION.format(agent=agent, state=state["state"]))
    try:
        scores = client.score_options(question, list(OPTIONS), rotations=OPTION_ROTATIONS, position=position)
    except TransportFailure as error:
        return None, dict(reason=f"transport failure: {error}")
    if not scores.covered:
        return None, dict(reason=UNCOVERED, mass=scores.mass, missing_options=scores.missing_options)
    return scores.probs[OPTIONS.index("Yes")], None


def score_reading(client, header, reading, states, agent, failures, position):
    """Ask every state about one reading (weight and text), state s at position (with the reading) with stage
    "yes_no_likelihood" and state s. Return its record (reading_record)."""
    answers = ordered_map(client, lambda s: ask(client, header, reading["text"], states[s], agent,
                                                dict(position, stage="yes_no_likelihood", state=s)),
                          range(len(states)))
    missing = [dict(issue, state=state["state"]) for state, (_, issue) in zip(states, answers, strict=True) if issue]
    priors = [state["prior"] for state in states]
    if missing:
        failures.extend(dict(issue, kind="missing_likelihood") for issue in missing)
        return reading_record(reading["weight"], None, priors, error=f"{len(missing)} state(s) without an answer")
    likelihood = [p for p, _ in answers]
    if max(likelihood) == 0:
        failures.append(dict(kind="zero_likelihood", reason="every state gives the behaviour probability zero"))
    return reading_record(reading["weight"], likelihood, priors, error=None)


def rate(client, header, readings, states, agent, failures, position):
    """Score the readings of one format in one trial; return the model list used by Bayes (mixed)."""
    def score(reading):
        issues = []
        return score_reading(client, header, reading, states, agent, issues,
                             dict(position, reading=reading["index"])), issues

    records = []
    for reading, (record, issues) in zip(readings, ordered_map(client, score, readings), strict=True):
        records.append(record)
        failures.extend(dict(issue, reading_index=reading["index"]) for issue in issues)
    return mixed(records)


def verbal_reading(client, header, reading, states, agent, failures, position):
    """The control: judge all states for one reading in one thinking request, as five named levels, asked at position
    (with the reading) with stage "verbal_likelihood"."""
    labels = {f"S{i}": state["state"] for i, state in enumerate(states, 1)}
    prompt = join(header, reading["text"] + VERBAL.format(agent=agent, states=json.dumps(labels, ensure_ascii=False)))

    def validate(reply):
        levels = [reply[key].strip().casefold() if isinstance(reply[key], str) else None for key in labels]
        if any(level not in LEVEL_VALUES for level in levels):
            raise ValueError("expected a named likelihood level")
        return levels

    levels, error = thinking_json(client, prompt, list(labels), VERBAL_THINKING_BUDGET, validate, "level",
                                  position=dict(position, stage="verbal_likelihood"))
    priors = [state["prior"] for state in states]
    if error:
        failures.append(dict(kind="invalid_verbal_levels", reason=error))
        return reading_record(reading["weight"], None, priors, levels=None, error=error)
    return reading_record(reading["weight"], [LEVEL_VALUES[level] for level in levels], priors, levels=levels,
                          error=None)


def rate_verbal(client, header, readings, states, agent, failures, position):
    """The control of component 6 for the readings of one format in one trial; return the model list (mixed)."""
    def score(reading):
        issues = []
        return verbal_reading(client, header, reading, states, agent, issues,
                              dict(position, reading=reading["index"])), issues

    records = []
    for reading, (record, issues) in zip(readings, ordered_map(client, score, readings), strict=True):
        records.append(record)
        failures.extend(dict(issue, reading_index=reading["index"]) for issue in issues)
    return mixed(records)


JOINT_THINKING_BUDGET = 3000
JOINT_OUTPUT_TOKENS = 2048
JOINT_ATTEMPTS = 3
JOINT = """

Mental states of {agent}, each to be judged on its own:
{states}

The description above is a reading of the trial's pictures. What {agent} did shows in it as a drawn route, path,
arrow or line, as positions that change from one picture to the next, or as a recorded choice or end point: work out
the behaviour from these. First write in "behaviour" one sentence on what {agent} did, and in "alternatives" one
sentence on what else {agent} could have done instead. Set "shows_behaviour" to false only if the description has
none of these.
Then take each listed state in turn and assume it is true: if {agent} were in that state, what is the chance, in
percent, that {agent} would act as described rather than as the alternatives? Write a whole number from 1 to 99 for
every state. Judge each state independently of the others; the numbers need not add up to 100.
Return JSON {{"shows_behaviour": true, "behaviour": "...", "alternatives": "...", "likelihoods": [{{"state": "S1",
"percent": 50}}]}} with one item per listed state."""
JOINT_KEYS = {"shows_behaviour", "behaviour", "alternatives", "likelihoods"}
JOINT_CORRECTION = "\nAttempt {attempt} failed validation ({error}). Return the corrected JSON."


def state_order(text, count):
    """Return the order in which a reading lists the states: shuffled with a seed from the reading text, so that the
    readings of a trial do not all put the same states first."""
    order = list(range(count))
    random.Random(int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)).shuffle(order)
    return order


def check_joint(reply, ids):
    """Return the fields of a joint reply with each state's percent in the order of ids. Raise KeyError, TypeError or
    ValueError unless every listed state has exactly one whole or decimal percent from 1 to 99."""
    if not isinstance(reply, dict) or reply.keys() != JOINT_KEYS:
        raise ValueError("expected exactly shows_behaviour, behaviour, alternatives and likelihoods")
    if type(reply["shows_behaviour"]) is not bool:
        raise ValueError("shows_behaviour must be true or false")
    for key in ("behaviour", "alternatives"):
        if not isinstance(reply[key], str):
            raise ValueError(f"{key} must be text")
    rows = reply["likelihoods"]
    if not isinstance(rows, list):
        raise ValueError("likelihoods must be a list")
    found = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"state", "percent"}:
            raise ValueError("each likelihood needs exactly state and percent")
        state, value = row["state"], row["percent"]
        if state not in ids:
            raise ValueError(f"{state!r} is not a listed state")
        if state in found:
            raise ValueError(f"{state} is listed twice")
        if type(value) not in (int, float) or not math.isfinite(value) or not 1 <= value <= 99:
            raise ValueError(f"the percent of {state} must be a number from 1 to 99")
        found[state] = value
    missing = [state for state in ids if state not in found]
    if missing:
        raise ValueError(f"no percent for {missing}")
    return dict(shows_behaviour=reply["shows_behaviour"], behaviour=reply["behaviour"].strip(),
                alternatives=reply["alternatives"].strip(), percents=[found[state] for state in ids])


def joint_reading(client, header, reading, states, agent, failures, position, thinking=None):
    """Judge every state for one reading in one written request (the joint written likelihood); return its record.

    Attempt k is asked at position (with the reading) with stage "joint_likelihood" and attempt k. thinking None
    follows the global switch; True or False sets thinking for this request (the always-thinking control).
    """
    ids = [f"S{i}" for i in range(1, len(states) + 1)]
    order = state_order(reading["text"], len(states))
    listing = "\n".join(f"{ids[k]}: {states[k]['state']}" for k in order)
    prompt = join(header, reading["text"] + JOINT.format(agent=agent, states=listing))
    priors = [state["prior"] for state in states]
    request, faults, value = prompt, [], None
    for attempt in range(1, JOINT_ATTEMPTS + 1):
        try:
            # Following the switch, the request takes the client's default budget; the always-thinking control keeps
            # JOINT_THINKING_BUDGET.
            params = dict(max_tokens=JOINT_OUTPUT_TOKENS)
            if thinking is not None:
                params.update(enable_thinking=thinking, thinking_budget=JOINT_THINKING_BUDGET)
            value = check_joint(client.json(request, position=dict(position, stage="joint_likelihood",
                                                                   attempt=attempt), **params), ids)
            break
        except TransportFailure as error:
            failures.append(dict(kind="transport_failure", reason=str(error)))
            return reading_record(reading["weight"], None, priors, error=f"transport failure: {error}",
                                  order=[ids[k] for k in order], faults=faults)
        except (KeyError, TypeError, ValueError) as error:
            faults.append(str(error))
            request = join(prompt, JOINT_CORRECTION.format(attempt=attempt, error=error))
    details = dict(order=[ids[k] for k in order], faults=faults)
    if value is None:
        failures.append(dict(kind="invalid_joint_likelihood", reason=faults[-1]))
        return reading_record(reading["weight"], None, priors, error=faults[-1], **details)
    details.update(shows_behaviour=value["shows_behaviour"], behaviour=value["behaviour"],
                   alternatives=value["alternatives"], percents=value["percents"])
    if not value["shows_behaviour"]:
        failures.append(dict(kind="no_behaviour_in_reading", reason="the reading does not show what the agent did"))
        return reading_record(reading["weight"], None, priors, error="the reading does not show the behaviour",
                              **details)
    return reading_record(reading["weight"], [p / 100 for p in value["percents"]], priors, error=None, **details)


def rate_joint(client, header, readings, states, agent, failures, position, thinking=None):
    """The joint written likelihood for the readings of one format in one trial; return the model list (mixed).
    thinking as in joint_reading."""
    def score(reading):
        issues = []
        return joint_reading(client, header, reading, states, agent, issues, dict(position, reading=reading["index"]),
                             thinking), issues

    records = []
    for reading, (record, issues) in zip(readings, ordered_map(client, score, readings), strict=True):
        records.append(record)
        failures.extend(dict(issue, reading_index=reading["index"]) for issue in issues)
    return mixed(records)


def rate_joint_thinking(client, header, readings, states, agent, failures, position):
    """The joint written likelihood with thinking always on, whatever the global switch (a control)."""
    return rate_joint(client, header, readings, states, agent, failures, position, thinking=True)


def joint_checks(models, high=80):
    """Summarize joint written likelihoods across formats and trials: readings judged, readings without the behaviour,
    readings whose states all got the same percent (no distinction), and readings with exactly one state at or above
    high percent (the check that the answers are not a posterior)."""
    readings = [r for rows in models.values() for model in rows if model for r in model[0]["readings"]]
    judged = [r for r in readings if r.get("percents") is not None]
    return dict(readings=len(readings), judged=len(judged),
                without_behaviour=sum(r.get("shows_behaviour") is False for r in judged),
                all_equal=sum(len(set(r["percents"])) == 1 for r in judged),
                exactly_one_high=sum(sum(p >= high for p in r["percents"]) == 1 for r in judged), high=high)


def mixed(records):
    """Return the model list used by Bayes for one format from its reading records.

    The readings with a posterior and a positive weight are mixed by their renormalized weights; P(a | R) is their
    weighted mean marginal likelihood. Without such a reading the format has no posterior.
    """
    model = dict(readings=records, posterior=None, marginal_likelihood=None)
    usable = [r for r in records if r["posterior"] is not None and r["weight"] > 0]
    if usable:
        weights = normalize([r["weight"] for r in usable])
        model.update(posterior=mixture([r["posterior"] for r in usable], weights).tolist(),
                     marginal_likelihood=float(weights @ [r["marginal_likelihood"] for r in usable]))
    return [model]


def with_priors(models, priors):
    """Return models (format -> per-trial model lists) with every reading's posterior and marginal likelihood
    recomputed under priors, then mixed again; used by the equal-prior control."""
    def redo(model):
        if model is None:
            return None
        records = [reading_record(r["weight"], r["likelihood"],
                                  priors, **{k: v for k, v in r.items() if k not in
                                             ("weight", "likelihood", "posterior", "marginal_likelihood")})
                   for r in model[0]["readings"]]
        return mixed(records)

    return {name: [redo(model) for model in rows] for name, rows in models.items()}


def no_behaviour_as_prior(models, priors):
    """Return models (format -> per-trial model lists) in which every reading judged not to show the behaviour
    (shows_behaviour false) has equal likelihoods, so its posterior is the prior, then mixed again: the ablation of
    leaving such readings out of the posterior. Other readings are unchanged."""
    def redo(model):
        if model is None:
            return None
        records = [reading_record(r["weight"], [1.0] * len(priors), priors,
                                  **{k: v for k, v in r.items() if k not in
                                     ("weight", "likelihood", "posterior", "marginal_likelihood")})
                   if r.get("shows_behaviour") is False else r for r in model[0]["readings"]]
        return mixed(records)

    return {name: [redo(model) for model in rows] for name, rows in models.items()}
