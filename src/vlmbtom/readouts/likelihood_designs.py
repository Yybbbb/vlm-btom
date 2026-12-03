"""Three other ways to read component 6c's P(move made | state, step, reading), as ablations off by default.

The model reads that probability from one letter-option question over the moves offered at the step (key_steps). The
service returns at most five alternatives (on qwen3.8-flash, top_logprobs above 5 was refused by the 2026-12-02 probe;
qwen3.8-27b was not probed), so with many moves the letter of the move made is often missing and the reading gets no
likelihood. Each design asks with the model's inputs, built by key_steps.step_question (the instruction text, the
situation before the step, "Assume this is true: <state>", the agent, the moves offered at the step), and scores with
client.score_options: thinking off, one token, letters, missing alternatives bounded at the fifth-best probability.

Each request of a design is its own ask, sent even when its prompt equals another request's (such as 6c's): its
position is the stage named for the design at the model's key_step_likelihood indices (task, trial, format, reading,
state, key_step) with the design's own indices below.

- likelihood_by_elimination: in each of the OPTION_ROTATIONS orders (order 0, 1), round 1 asks the model's question.
  While the move made is not returned, the options whose letters were returned are removed and the question is asked
  again over the rest, in their order, relabelled from A. Each round is one request at order and round (from 1), so
  score_options gives it option_order 0. P = q_k(m) * prod_{j<k} (1 - sum of q_j over the options returned in round
  j), q_j normalized over round j's options as one order of the model's question; averaged over the orders. When the
  move made is the only option left it is not asked: q = 1, so the order's P rests on the bounded share of its missing
  letter, an upper bound as in the model. A round with no option letter leaves no probability. Exact if the model's
  choices among the remaining options keep their proportions when options are removed.
- likelihood_by_move_kind: P = P(kind of m) * P(m | kind). Stage 1 (request "kind") asks KIND_QUESTION over the
  task's MOVE_KINDS that hold a move offered at the step, shown by their labels; stage 2 (request "move") is the
  model's question over the offered moves of the kind of m. Each stage as the model's question (two orders averaged,
  missing alternatives bounded); a stage with one option is not asked, probability 1. A needed letter missing in
  either order leaves no probability.
- likelihood_by_yes_no: for each offered move o (at move o), YES_NO_QUESTION answered Yes or No as the whole-reading
  match asks (whole_reading_match.yes_probability; option_order 0 lists Yes first, 1 No first): s(o) = P(Yes) over the
  two letters, averaged over the two orders; P = s(m) / sum s(o). A Yes or No letter missing in any of these questions
  leaves no probability.

The reading's likelihood is the product over its key steps, as in the model. A step without a probability leaves the
reading without a likelihood, recorded as invalid_<design>; a likelihood of zero under every state leaves it without a
posterior, recorded as zero_likelihood_<design>, as the model keeps zero_likelihood apart. Key steps, situations and
states are the model's.
"""
import math

import numpy as np

from ..inference import posterior
from ..vlm.client import OPTION_ROTATIONS, TransportFailure, option_orders, ordered_map
from . import whole_reading_match
from .key_steps import NEXT_MOVE, mixed, step_question

DESIGNS = ("likelihood_by_elimination", "likelihood_by_move_kind", "likelihood_by_yes_no")
KIND_QUESTION = "Which kind of move is the next move of {agent}?"
YES_NO_QUESTION = "Is the next move of {agent} to {move}?"


def check_kinds(kinds, moves):
    """Raise ValueError unless kinds (label -> moves) puts each of moves in exactly one nonempty kind."""
    listed = [move for members in kinds.values() for move in members]
    if not all(kinds.values()) or sorted(listed) != sorted(moves):
        raise ValueError("the move kinds must put each listed move in exactly one kind")


def by_elimination(client, question, options, move, position):
    """Score the move made by sequential elimination in each cyclic order of options, each round asked at position
    with order (the order's index) and round (from 1).

    Return (P(move), detail, None) or (None, detail, reason). detail holds, per order, its rounds (the options asked,
    the returned options with their normalized probabilities, and the move's) and the order's probability.
    """
    def eliminate(job):
        order, presentation = job
        remaining, remainder, rounds = list(presentation), 1.0, []
        while len(remaining) > 1:
            number = len(rounds) + 1
            try:
                scores = client.score_options(question, remaining, position=dict(position, order=order, round=number),
                                              rotations=1, bound_missing=True)
            except TransportFailure as error:
                return dict(rounds=rounds, probability=None), f"round {number}: transport failure: {error}"
            returned = [option for option in remaining if option not in scores.missing_options[0]]
            q = dict(zip(remaining, scores.probs, strict=True))
            rounds.append(dict(options=remaining, returned={option: q[option] for option in returned}, move=q[move]))
            if move in returned:
                return dict(rounds=rounds, probability=remainder * q[move]), None
            if not returned:
                return dict(rounds=rounds, probability=None), f"round {number} returned no option letter"
            remainder *= 1 - math.fsum(q[option] for option in returned)
            remaining = [option for option in remaining if option not in returned]
        # The move made is the only option left: its probability among the remaining options is 1, not asked.
        return dict(rounds=rounds, probability=remainder), None

    orders = ordered_map(client, eliminate, list(enumerate(option_orders(list(options), OPTION_ROTATIONS))))
    detail = [order for order, _ in orders]
    reasons = [f"order {k + 1}: {reason}" for k, (_, reason) in enumerate(orders) if reason]
    if reasons:
        return None, detail, "; ".join(reasons)
    return sum(order["probability"] / len(detail) for order in detail), detail, None


def _stage(client, question, options, needed, position):
    """Return one stage's record: the probability of needed among options from question asked at position (two
    orders averaged, missing alternatives bounded), None when its letter is missing in either order; one option is
    not asked: 1."""
    if len(options) == 1:
        return dict(options=options, asked=False, probability=1.0, missing_options=None)
    scores = client.score_options(question, options, position=position, rotations=OPTION_ROTATIONS,
                                  bound_missing=True)
    covered = not any(needed in names for names in scores.missing_options)
    return dict(options=options, asked=True, probability=scores.probs[options.index(needed)] if covered else None,
                missing_options=scores.missing_options)


def by_move_kind(client, question, agent, options, move, kinds, position):
    """Score the move made in two stages, its kind among the kinds offered, then the move within its kind, asked at
    position with request "kind" and "move".

    question(text) returns the step's question ending in text; kinds maps each kind's label to its moves. Return
    (P(move), detail, None) or (None, detail, reason); detail holds the two stage records.
    """
    kind = next(label for label, members in kinds.items() if move in members)
    offered = [label for label, members in kinds.items() if any(option in members for option in options)]
    within = [option for option in options if option in kinds[kind]]
    try:
        stages = dict(kind=_stage(client, question(KIND_QUESTION.format(agent=agent)), offered, kind,
                                  dict(position, request="kind")),
                      move=_stage(client, question(NEXT_MOVE.format(agent=agent)), within, move,
                                  dict(position, request="move")))
    except TransportFailure as error:
        return None, None, f"transport failure: {error}"
    missing = [f"{needed} is missing from the top log probabilities"
               for needed, record in (("the kind of the move made", stages["kind"]), ("the move made", stages["move"]))
               if record["probability"] is None]
    if missing:
        return None, stages, "; ".join(missing)
    return stages["kind"]["probability"] * stages["move"]["probability"], stages, None


def by_yes_no(client, question, agent, options, move, position):
    """Score the move made from one Yes/No question per offered move o, asked at position with move o, s(o) = P(Yes),
    normalized over the moves.

    question(text) returns the step's question ending in text. Return (P(move), detail, None) or
    (None, detail, reason); detail maps each move to s(o), or None when its question has no result.
    """
    replies = ordered_map(client, lambda option: whole_reading_match.yes_probability(
        client, question(YES_NO_QUESTION.format(agent=agent, move=option)), dict(position, move=option)), options)
    detail = {option: p for option, (p, _) in zip(options, replies, strict=True)}
    reasons = [f"{option}: {issue['reason']}" for option, (_, issue) in zip(options, replies, strict=True) if issue]
    if reasons:
        return None, detail, "; ".join(reasons)
    return detail[move] / math.fsum(detail.values()), detail, None


def step_probability(client, design, question, agent, options, move, kinds, position):
    """Return (P(move), detail, reason or None) of one key step under design, its requests asked at position;
    question(text) returns the step's question ending in text, kinds the task's move kinds (likelihood_by_move_kind
    only)."""
    if design == "likelihood_by_elimination":
        return by_elimination(client, question(NEXT_MOVE.format(agent=agent)), options, move, position)
    if design == "likelihood_by_move_kind":
        return by_move_kind(client, question, agent, options, move, kinds, position)
    if design == "likelihood_by_yes_no":
        return by_yes_no(client, question, agent, options, move, position)
    raise ValueError(f"unknown likelihood design {design!r}")


def score_reading(client, design, prefix, reading, states, agent, kinds, failures, position):
    """Score one reading record of the model (key_steps.score_reading) again with design. Return the reading's
    record: the model's, with the design's per-state step probabilities and details, likelihood and posterior.

    State s against key step k is asked at position (task, trial, format and reading) with stage design, state s and
    key_step k, as the model's key_step_likelihood. A reading without key steps keeps no likelihood; the model records
    why. A step without a probability under some state leaves the reading without a likelihood, recorded as
    invalid_<design>; a likelihood of zero under every state leaves it without a posterior, recorded as
    zero_likelihood_<design>.
    """
    record = dict(reading, likelihood=None, posterior=None, marginal_likelihood=None)
    if not reading["steps"]:
        return record
    steps = [dict(picture=step["picture"], move=step["move"], options=step["options"], situation=step["situation"])
             for step in reading["steps"]]
    record["steps"] = steps

    def score(job):
        s, k = job
        step = steps[k]

        def question(text):
            return step_question(prefix, step["situation"], states[s]["state"], text)

        return step_probability(client, design, question, agent, step["options"], step["move"], kinds,
                                dict(position, stage=design, state=s, key_step=k))

    jobs = [(s, k) for s in range(len(states)) for k in range(len(steps))]
    results = iter(ordered_map(client, score, jobs))
    for step in steps:
        step["probabilities"], step["details"] = [], []
    for s in range(len(states)):
        for step in steps:
            probability, detail, reason = next(results)
            step["probabilities"].append(probability)
            step["details"].append(detail)
            if reason:
                failures.append(dict(kind=f"invalid_{design}", picture=step["picture"], state=s, reason=reason))
    if any(probability is None for step in steps for probability in step["probabilities"]):
        return record
    likelihood = [math.prod(step["probabilities"][s] for step in steps) for s in range(len(states))]
    record["likelihood"] = likelihood
    if max(likelihood) == 0:
        failures.append(dict(kind=f"zero_likelihood_{design}",
                             reason="every state gives the moves made probability zero"))
        return record
    priors = [state["prior"] for state in states]
    record.update(posterior=posterior(priors, likelihood).tolist(),
                  marginal_likelihood=float(np.dot(priors, likelihood)))
    return record


def rate(client, design, prefix, model, indices, states, agent, kinds, failures, position):
    """Score the readings of one format's model (key_steps.rate) again with design and mix their posteriors with
    the model's reading weights. Return the model list used by Bayes, as key_steps.rate.

    indices holds each reading's index in run_task, which the model's reading records do not carry; a reading is
    scored at position (task, trial and format) with that reading, which also names it in failures.
    """
    def score(job):
        reading, index = job
        issues = []
        return score_reading(client, design, prefix, reading, states, agent, kinds, issues,
                             dict(position, reading=index)), issues

    jobs = list(zip(model[0]["readings"], indices, strict=True))
    records = []
    for (_, index), (record, issues) in zip(jobs, ordered_map(client, score, jobs), strict=True):
        records.append(record)
        failures.extend(dict(issue, reading_index=index) for issue in issues)
    return mixed(records)
