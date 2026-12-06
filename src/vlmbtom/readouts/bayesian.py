"""Components 7-8: Bayes per reading with the likelihood sharpened by gamma, mixtures over readings and formats,
and the states' expected answers; also the thinking-JSON helper the reading-weight checks share."""

import json
import sys

import numpy as np

from ..inference import mixture, posterior
from ..vlm.client import TransportFailure, join

# thinking_json sends max_tokens = thinking budget + JSON_HEADROOM, with attempts allowing one correction. On this
# service max_tokens bounds the reply after thinking, not thinking and reply together: stored thinking replies that
# stopped at max_tokens have completion tokens = reasoning tokens + max_tokens. The reply therefore has the whole
# budget + JSON_HEADROOM tokens, not JSON_HEADROOM alone.
JSON_HEADROOM = 256
JSON_ATTEMPTS = 2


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
    """Compute one posterior per state group using the surviving readings of one format (component 7).

    Per reading: prior x (likelihood / its maximum) ** gamma, normalized; the readings are mixed by their weights
    (equal unless a reading-weight ablation reweighted them).
    """
    if not models or any(model["posterior"] is None for model in models):
        return None
    groups = []
    for group, model in zip(states, models, strict=True):
        priors = [state["prior"] for state in group]
        readings = [r for r in model["readings"] if r["posterior"] is not None and r["weight"] > 0]
        probabilities = [posterior(priors, np.power(np.asarray(r["likelihood"]) / np.max(r["likelihood"]), gamma))
                         for r in readings]
        groups.append(mixture(probabilities, [r["weight"] for r in readings]))
    return groups


def posterior_answers(formats, states, weights=None):
    """Mix the available formats' posteriors, with equal mass unless weights are given, then take each question's
    expected answer under the mixed posterior: the sum over states of posterior x state score (component 8)."""
    if not formats:
        return None
    answers = {}
    for group, distributions in zip(states, zip(*formats, strict=True), strict=True):
        mixed = np.mean(distributions, axis=0) if weights is None else mixture(distributions, weights)
        for tag in group[0]["answers"]:
            answers[tag] = float(mixed @ [state["answers"][tag] for state in group])
    return answers
