"""Request and sampling settings shared by scene readers."""

import json

import numpy as np

from ..vlm.client import OPTION_ROTATIONS, ordered_map

# The reader protocol samples five readings, seeds 0 to 4, at the client's shared sampling settings.
CANDIDATE_SEEDS = tuple(range(5))
# Option draws: the most probable option per question, then five random draws (seeds 1 to 5).
OPTION_DRAWS = 6


# Whole-picture requests reserve this many completion tokens for JSON.
JSON_TOKENS = 1024


def proposals(client, path, prompt):
    """Ask client about picture path with prompt once per seed. Yield raw, scene, reason and seed.

    Client errors propagate. Malformed replies carry a reason."""
    def ask(seed):
        """Return the decoded candidate for seed. Client errors propagate."""
        raw = client.text(prompt, image=path, seed=seed,
                          max_tokens=JSON_TOKENS, response_format={"type": "json_object"})
        return dict(parse_reply(raw), seed=seed)

    yield from ordered_map(client, ask, CANDIDATE_SEEDS)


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
    for seed in range(OPTION_DRAWS):
        rng = np.random.default_rng(seed)
        indices = [rng.choice(len(p), p=p) if seed else np.argmax(p) for p in distributions]
        yield seed, indices
