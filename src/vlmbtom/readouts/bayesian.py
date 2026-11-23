"""Infer mental states from behaviour, then average their question-specific answers."""

import json
import sys

import numpy as np

from ..inference import mixture, normalize, posterior
from ..vlm.client import ordered_map

# Free choice specified by the readout protocol, fixed before scoring.
LEVEL_VALUES = {
    "very unlikely": 0.05,
    "unlikely": 0.25,
    "as likely as not": 0.50,
    "likely": 0.75,
    "very likely": 0.95,
}
# Proposal thinking budget and validation attempts from the task protocol.
THINKING_BUDGET = 8000
ATTEMPTS = 3

JOINT_THINKING_BUDGET = 3000
JSON_HEADROOM = 256
JSON_ATTEMPTS = 2
MIN_STATES = 2
MAX_STATES = 10
ENDPOINTS = ("low", "high")

PROPOSE = (
    f'List {MIN_STATES} to {MAX_STATES} mutually exclusive mental states covering all plausible alternatives. Exactly one must hold in any trial. '
    'Use the agent as the subject of each sentence. Do not describe the participant or how a participant reads the scene. '
    'Describe each in one sentence about what the agent wants, believes, knows or intends, '
    'independent of any particular trial. Give a positive prior weight for how common it '
    'is before seeing any behaviour. For every question give the numeric answer a participant '
    'would give if the state were certain. Return JSON {"states":[{"state":"...",'
    '"prior":1,"answers":{"question tag":0}}]}.'
)
POLES = (
    'For every question describe in one sentence each the mental state of the agent '
    'at its low and high endpoints. Make the agent the subject of each sentence. '
    'Do not describe the participant or how a participant reads the scene. Return JSON keyed by question tag, with each value '
    'of the form {"low":"...","high":"..."}.'
)
REASON_ABOUT_BEHAVIOUR = (
    "In your thinking, make one brief comparison grounded in the reading. Identify the agent's "
    "observed behaviour, trace its consequence, and compare it with a feasible alternative. "
    "Use only the observations needed for this comparison. If a consequence is uncertain, "
    "carry that uncertainty into the judgment."
)
LEVEL_LIST = ", ".join(LEVEL_VALUES)
JOINT = (
    "\n\nConsider each of these mental states in turn, assuming it is true for that judgment:\n{states}\n"
    + REASON_ABOUT_BEHAVIOUR +
    "\nUse that same comparison for each state independently. How likely would the observed behaviour be if that state were true? "
    "The likelihoods across states need not sum to one. Return one JSON object mapping each listed "
    "state ID to exactly one of these levels: " + LEVEL_LIST + "."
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


def _endpoint_states(reply, scales):
    """Build endpoint pairs from reply and tag-to-range scales.

    Return one list of state/prior/answers records per tag. Raise ValueError,
    KeyError or TypeError for malformed endpoint descriptions.
    """
    if not isinstance(reply, dict) or reply.keys() != scales.keys():
        raise ValueError("expected one low/high pair for every question tag")
    groups = []
    for tag, scale in scales.items():
        pair = []
        for end, value in zip(ENDPOINTS, scale, strict=True):
            pair.append(dict(state=_sentence(reply[tag][end]), prior=1 / len(ENDPOINTS), answers={tag: value}))
        groups.append(pair)
    return groups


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


def prepare(client, prefix, queries, method="proposed"):
    """Ask client for states using instructions prefix and task queries only.

    method selects proposed or poles.
    Return lists of state/prior/answers records, one list per independent model.
    Raise ValueError on invalid settings or exhausted validation. Transport errors propagate.
    """
    if method not in ("proposed", "poles"):
        raise ValueError("unknown state method")
    fields = ("tag", "prompt", "min", "max", "low_label", "mid_label", "high_label", "options")
    formats = [{field: q[field] for field in fields if field in q} for q in queries]
    scales = {q["tag"]: (q["min"], q["max"]) for q in formats}
    prompt = prefix + json.dumps(formats, ensure_ascii=False) + "\n\n" + (PROPOSE if method == "proposed" else POLES)
    request = prompt
    for attempt in range(ATTEMPTS):
        try:
            reply = client.json(request, enable_thinking=True, thinking_budget=THINKING_BUDGET, max_tokens=THINKING_BUDGET)
            if method == "poles":
                return _endpoint_states(reply, scales)
            return _proposed_states(reply, scales)
        except (KeyError, TypeError, ValueError) as error:
            if attempt + 1 == ATTEMPTS:
                raise InvalidStates(f"state validation failed after {ATTEMPTS} attempts: {error}") from error
            request = prompt + f"\nAttempt {attempt + 1} failed validation ({error}). Return the corrected JSON."


class DuplicateJSONKey(ValueError):
    """Repeated key in a model reply."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKey(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _stated_levels(client, prompt, pictures, keys):
    """Read the final answer only. A distinct correction request permits one cacheable retry."""
    expected = list(keys)

    def validate(obj):
        levels = [obj[k].strip().casefold() if isinstance(obj[k], str) else None for k in expected]
        if any(level not in LEVEL_VALUES for level in levels):
            raise ValueError("expected a named likelihood level")
        return levels

    return thinking_json(client, prompt, pictures, expected, JOINT_THINKING_BUDGET, validate)


def thinking_json(client, prompt, pictures, expected, budget, validate):
    """Validate only final JSON, with one cacheable correction for a malformed answer."""
    params = dict(enable_thinking=True, thinking_budget=budget, max_tokens=budget + JSON_HEADROOM,
                  response_format={"type": "json_object"})
    request = prompt
    for attempt in range(JSON_ATTEMPTS):
        try:
            raw = client.text(request, image=pictures, **params)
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
            # Correction prompts and persisted fault strings belong to the replay protocol.
            reason = str(error)
            if isinstance(error, DuplicateJSONKey):
                print(reason, file=sys.stderr)
                reason = "duplicate state ID"
            if attempt + 1 == JSON_ATTEMPTS:
                return None, reason
            request = prompt + f"\nThe previous answer failed validation ({reason}). Return the requested format."


def _thinking_reading(client, prefix, text, pictures, states):
    """Judge all states for one reading, preserving the grouping used by Bayes."""
    flat = [state["state"] for group in states for state in group]
    labels = {f"S{i}": state for i, state in enumerate(flat, 1)}
    prompt = prefix + text + JOINT.format(states=json.dumps(labels, ensure_ascii=False))
    levels, error = _stated_levels(client, prompt, pictures, labels)
    if error:
        return [None] * len(flat), [error]
    return levels, []


def _reading_posterior(weight, priors, likelihood, levels):
    return dict(weight=float(weight), levels=levels, likelihood=list(likelihood),
                posterior=posterior(priors, likelihood).tolist(),
                marginal_likelihood=float(np.dot(priors, likelihood)))


def rate(client, prefix, states, failures, *, readings):
    """Judge weighted readings jointly and return the posterior records for each state group.

    A failed judgment excludes its reading from every group and records the reason.
    Cache misses and transport errors propagate.
    """
    scenes = list(readings)
    if not scenes or any(text is None for text, _, _ in scenes):
        raise ValueError("each reading needs a text block")
    raw_weights = np.asarray([weight for _, _, weight in scenes], dtype=float)
    if raw_weights.ndim != 1 or not np.isfinite(raw_weights).all():
        raise ValueError("each reading needs one finite weight")
    if (raw_weights < 0).any() or raw_weights.max() == 0:
        raise ValueError("reading weights must be nonnegative with positive total mass")
    weights = normalize(raw_weights / raw_weights.max())
    models = []

    def assess(scene):
        text, pictures, _ = scene
        return _thinking_reading(client, prefix, text, pictures, states)

    judgements = ordered_map(client, assess, scenes)
    for i, (_, errors) in enumerate(judgements):
        if errors:
            failures.append(dict(kind="unassessable_reading", reading_index=i, reason=" | ".join(errors)))
    offset_in_states = 0
    for group in states:
        priors = [s["prior"] for s in group]
        records = []
        for (stated, errors), weight in zip(judgements, weights, strict=True):
            named = stated[offset_in_states:offset_in_states + len(group)]
            likelihood = [LEVEL_VALUES.get(level) for level in named]
            if errors:
                records.append(dict(weight=float(weight), levels=named, likelihood=likelihood,
                                    posterior=None, marginal_likelihood=None))
            else:
                records.append(_reading_posterior(weight, priors, likelihood, named))
        offset_in_states += len(group)
        models.append(dict(readings=records, posterior=None, marginal_likelihood=None))

    for model in models:
        usable = [r for r in model["readings"] if r["posterior"] is not None and r["weight"] > 0]
        if not usable:
            continue
        kept_weights = normalize([r["weight"] for r in usable])
        mixed = mixture([r["posterior"] for r in usable], kept_weights)
        model.update(posterior=mixed.tolist(),
                     marginal_likelihood=float(kept_weights @ [r["marginal_likelihood"] for r in usable]))
    return models


def format_posteriors(models, states, gamma, equal_priors=False):
    """Compute one posterior per state group using the surviving readings of one format."""
    if not models or any(model["posterior"] is None for model in models):
        return None
    groups = []
    for group, model in zip(states, models, strict=True):
        priors = [1 if equal_priors else state["prior"] for state in group]
        readings = [r for r in model["readings"] if r["posterior"] is not None and r["weight"] > 0]
        probabilities = [posterior(priors, np.power(r["likelihood"] / np.max(r["likelihood"]), gamma))
                         for r in readings]
        groups.append(mixture(probabilities, [r["weight"] for r in readings]))
    return groups


def posterior_answers(formats, states):
    """Give each available format the same mass, then take expected scale answers."""
    if not formats:
        return None
    answers = {}
    for group, distributions in zip(states, zip(*formats, strict=True), strict=True):
        mixed = np.mean(distributions, axis=0)
        for tag in group[0]["answers"]:
            answers[tag] = float(mixed @ [state["answers"][tag] for state in group])
    return answers
