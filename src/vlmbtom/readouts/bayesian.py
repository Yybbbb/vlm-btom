"""Propose a trial's mental states and priors, apply Bayes per format, then average the states' answers."""

import json
import sys

import numpy as np

from ..inference import mixture, normalize, posterior
from ..vlm.client import TransportFailure, join

# Proposal thinking budget and validation attempts from the task protocol.
THINKING_BUDGET = 8000
ATTEMPTS = 3

# thinking_json sends max_tokens = thinking budget + JSON_HEADROOM, with attempts allowing one correction. On this
# service max_tokens bounds the reply after thinking, not thinking and reply together: stored thinking replies that
# stopped at max_tokens have completion tokens = reasoning tokens + max_tokens. The reply therefore has the whole
# budget + JSON_HEADROOM tokens, not JSON_HEADROOM alone.
JSON_HEADROOM = 256
JSON_ATTEMPTS = 2
MIN_STATES = 2
MAX_STATES = 10

PROPOSE_IN_SITUATION = (
    f'List {MIN_STATES} to {MAX_STATES} mutually exclusive mental states of the agent in the situation above, covering all plausible '
    'alternatives. Exactly one must hold. '
    'Use the agent as the subject of each sentence. Do not describe the participant or how a participant reads the scene. '
    'Describe each in one sentence about what the agent wants, believes, knows or intends. Give a positive prior weight '
    'for how common it is in this situation before the agent acts. For every question give the numeric answer a participant '
    'would give if the state were certain. Return JSON {"states":[{"state":"...",'
    '"prior":1,"answers":{"question tag":0}}]}.'
)


def _sentence(value):
    """Return stripped state text from value. Raise ValueError for missing text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("state must be nonempty text")
    return value.strip()


def _number(value):
    """Return a finite numeric value. Raise ValueError for other JSON values."""
    if type(value) not in (float, int) or not -sys.float_info.max <= value <= sys.float_info.max:
        raise ValueError(f"expected a finite number, received {value!r}")
    return value


def _proposed_states(reply, scales):
    """Validate reply against tag-to-range scales and normalize the proposed priors.

    Return one joint list of state/prior/answers records nested in a list.
    Raise KeyError, TypeError or ValueError for a malformed proposal.
    """
    rows = reply["states"]
    if not isinstance(rows, list) or not MIN_STATES <= len(rows) <= MAX_STATES:
        raise ValueError(f"expected {MIN_STATES} to {MAX_STATES} states")
    states = []
    for row in rows:
        state = _sentence(row["state"])
        weight = _number(row["prior"])
        if weight <= 0:
            raise ValueError(f"prior must be positive for {state}")
        answers = row["answers"]
        if not isinstance(answers, dict) or answers.keys() != scales.keys():
            raise ValueError(f"expected answers for exactly {list(scales)}")
        for tag, (low, high) in scales.items():
            if not low <= _number(answers[tag]) <= high:
                raise ValueError(f"{tag} answer must be between {low} and {high}")
        states.append(dict(state=state, prior=weight, answers=answers))
    weights = np.array([s["prior"] for s in states], dtype=float)
    for record, weight in zip(states, normalize(weights / weights.max()), strict=True):
        record["prior"] = float(weight)
    return [states]


class InvalidStates(ValueError):
    """All state preparation attempts failed validation."""


def _question_formats(queries):
    fields = ("tag", "prompt", "min", "max", "low_label", "mid_label", "high_label", "options")
    formats = [{field: q[field] for field in fields if field in q} for q in queries]
    return formats, {q["tag"]: (q["min"], q["max"]) for q in formats}


def _validated_states(client, prompt, validate, position):
    """Request states for prompt until validate accepts the reply, with up to ATTEMPTS attempts, attempt k at
    position with attempt k."""
    request = prompt
    for attempt in range(ATTEMPTS):
        try:
            reply = client.json(request, position=dict(position, attempt=attempt), enable_thinking=True,
                                thinking_budget=THINKING_BUDGET, max_tokens=THINKING_BUDGET)
            return validate(reply)
        except (KeyError, TypeError, ValueError) as error:
            if attempt + 1 == ATTEMPTS:
                raise InvalidStates(f"state validation failed after {ATTEMPTS} attempts: {error}") from error
            request = join(prompt, f"\nAttempt {attempt + 1} failed validation ({error}). Return the corrected JSON.")


def prepare_in_situation(client, prefix, queries, situation, pictures=(), *, position):
    """Ask client for joint states and priors of one trial from instructions prefix, queries and situation text.

    situation describes the trial before the agent acts; pictures (the question picture, labelled)
    precede it. The request is the stage "states" at position (task and trial). Return one joint list of
    state/prior/answers records nested in a list. Raise InvalidStates on exhausted validation. Transport
    failures propagate.
    """
    formats, scales = _question_formats(queries)
    prompt = join(prefix, list(pictures), situation + "\n\n" + json.dumps(formats, ensure_ascii=False) + "\n\n"
                  + PROPOSE_IN_SITUATION)
    return _validated_states(client, prompt, lambda reply: _proposed_states(reply, scales),
                             dict(position, stage="states"))


class DuplicateJSONKey(ValueError):
    """Repeated key in a model reply."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKey(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def thinking_json(client, prompt, expected, budget, validate, name, max_tokens=None, *, position):
    """Validate only final JSON, with one correction for a malformed answer.

    Attempt k (the correction is attempt 1) is asked at position (which names the stage) with attempt k.
    max_tokens, the reply room after thinking, defaults to budget + JSON_HEADROOM. name calls the reply in the
    correction for a repeated key. Return (value, None) or (None, reason). A transport failure returns its reason
    without a correction.
    """
    params = dict(enable_thinking=True, thinking_budget=budget,
                  max_tokens=budget + JSON_HEADROOM if max_tokens is None else max_tokens,
                  response_format={"type": "json_object"})
    request = prompt
    for attempt in range(JSON_ATTEMPTS):
        try:
            raw = client.text(request, position=dict(position, attempt=attempt), **params)
        except TransportFailure as error:
            return None, f"transport failure: {error}"
        except IndexError:
            raw = None  # Completion had no choice.
        except KeyError as error:
            if error.args not in (("choices",), ("message",), ("content",)):
                raise
            raw = None
        try:
            if not isinstance(raw, str):
                raise ValueError("missing final answer")
            obj = json.loads(raw, object_pairs_hook=_unique_object)
            if not isinstance(obj, dict) or obj.keys() != set(expected):
                raise ValueError(f"expected exactly these keys: {', '.join(expected)}")
            return validate(obj), None
        except ValueError as error:
            # The correction prompt and the saved fault strings are part of what each check records.
            reason = str(error)
            if isinstance(error, DuplicateJSONKey):
                print(reason, file=sys.stderr)
                reason = f"a key is repeated in the {name} reply"
            if attempt + 1 == JSON_ATTEMPTS:
                return None, reason
            request = join(prompt, f"\nThe previous answer failed validation ({reason}). Return the requested format.")


def format_posteriors(models, states, gamma):
    """Compute one posterior per state group using the surviving readings of one format.

    Each reading's likelihood is divided by its maximum and raised to gamma before Bayes with the state priors.
    """
    if not models or any(model["posterior"] is None for model in models):
        return None
    groups = []
    for group, model in zip(states, models, strict=True):
        priors = [state["prior"] for state in group]
        readings = [r for r in model["readings"] if r["posterior"] is not None and r["weight"] > 0]
        probabilities = [posterior(priors, np.power(r["likelihood"] / np.max(r["likelihood"]), gamma))
                         for r in readings]
        groups.append(mixture(probabilities, [r["weight"] for r in readings]))
    return groups


def posterior_answers(formats, states, weights=None):
    """Mix the available formats' posteriors, with equal mass unless weights are given, then take expected scale answers."""
    if not formats:
        return None
    answers = {}
    for group, distributions in zip(states, zip(*formats, strict=True), strict=True):
        mixed = np.mean(distributions, axis=0) if weights is None else mixture(distributions, weights)
        for tag in group[0]["answers"]:
            answers[tag] = float(mixed @ [state["answers"][tag] for state in group])
    return answers
