"""Request and sampling settings shared by scene readers."""

import json

import numpy as np

from ..vlm.client import MAX_OUTPUT_TOKENS, OPTION_ROTATIONS, ordered_map

# The reader protocol samples five readings at the client's shared sampling settings, reading k with seed k (seeds 0 to
# 4, as on the main model).
CANDIDATE_READINGS = 5
# Option draws: the most probable option per question, then five random draws (seeds 1 to 5).
OPTION_DRAWS = 6


# Whole-picture requests reserve this many completion tokens for JSON: the service's maximum.
JSON_TOKENS = MAX_OUTPUT_TOKENS


def proposals(client, path, prompt, position):
    """Ask client about picture path with prompt CANDIDATE_READINGS times, reading k at position (which names the
    stage) with reading k and seed k. Yield raw, scene and reason in reading order.

    Client errors propagate. Malformed replies carry a reason."""
    def ask(reading):
        """Return the decoded candidate of one reading. Client errors propagate."""
        raw = client.text(prompt, image=path, position=dict(position, reading=reading), seed=reading,
                          max_tokens=JSON_TOKENS, response_format={"type": "json_object"})
        return parse_reply(raw)

    yield from ordered_map(client, ask, range(CANDIDATE_READINGS))


def parse_reply(raw):
    """Decode raw JSON text. Return raw, scene and reason. Invalid JSON sets a rejection reason."""
    try:
        return dict(raw=raw, scene=json.loads(raw), reason=None)
    except (json.JSONDecodeError, TypeError):
        return dict(raw=raw, scene=None, reason="invalid JSON")


def score_options(client, prompt, options, image, *, position, coverage=False):
    """Ask client to score options for prompt and image at position (which names the stage). Return options,
    probabilities and, when coverage is requested, covered. Client errors propagate."""
    result = client.score_options(prompt, options, image=image, position=position, rotations=OPTION_ROTATIONS)
    scores = dict(options=options, probabilities=result.probs)
    if coverage:
        scores["covered"] = result.covered
    return scores


def draws(distributions):
    """Yield (seed, option indices) for aligned distributions. Invalid probabilities raise ValueError."""
    for seed in range(OPTION_DRAWS):
        rng = np.random.default_rng(seed)
        indices = [rng.choice(len(p), p=p) if seed else np.argmax(p) for p in distributions]
        yield seed, indices
