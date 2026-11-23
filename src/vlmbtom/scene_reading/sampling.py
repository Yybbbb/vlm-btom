"""Request and sampling settings shared by scene readers."""

import json

import numpy as np

from ..vlm.client import ordered_map

# The reader protocol uses one greedy reading and five sampled alternatives.
CANDIDATE_SAMPLING = ((0, 0), *((0.7, seed) for seed in range(5)))


# Whole-picture requests reserve this many completion tokens for JSON.
JSON_TOKENS = 1024
# Two rotations balance the order of the single-token options.
OPTION_ROTATIONS = 2


def proposals(client, path, prompt):
    """Ask client about picture path with prompt. Yield raw, scene, reason, temperature and seed.

    Client errors propagate. Malformed replies carry a reason."""
    def ask(sample):
        """Return the decoded candidate for a temperature and seed pair. Client errors propagate."""
        temperature, seed = sample
        raw = client.text(prompt, image=path, temperature=temperature, seed=seed,
                          max_tokens=JSON_TOKENS, response_format={"type": "json_object"})
        return dict(parse_reply(raw), temperature=temperature, seed=seed)

    yield from ordered_map(client, ask, CANDIDATE_SAMPLING)


def parse_reply(raw):
    """Decode raw JSON text. Return raw, scene and reason. Invalid JSON sets a rejection reason."""
    try:
        return dict(raw=raw, scene=json.loads(raw), reason=None)
    except (json.JSONDecodeError, TypeError):
        return dict(raw=raw, scene=None, reason="invalid JSON")


def score_options(client, prompt, options, image, *, coverage=False):
    """Ask client to score options for prompt and image. Return options, probabilities
    and, when coverage is requested, covered. Client errors propagate."""
    result = client.score_options(prompt, options, image=image, rotations=OPTION_ROTATIONS)
    scores = dict(options=options, probabilities=result.probs)
    if coverage:
        scores["covered"] = result.covered
    return scores


def draws(distributions):
    """Yield (seed, option indices) for aligned distributions. Invalid probabilities raise ValueError."""
    for seed in range(len(CANDIDATE_SAMPLING)):
        rng = np.random.default_rng(seed)
        indices = [rng.choice(len(p), p=p) if seed else np.argmax(p) for p in distributions]
        yield seed, indices
