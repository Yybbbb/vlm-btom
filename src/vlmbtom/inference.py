"""Bayesian updates, weighted mixtures and response-scale conversions."""
import numpy as np

# A predicted answer is an expected scale answer, so it can land a rounding error below the scale minimum: a
# distribution weight (answer minus minimum) below zero by no more than this, in scale units, counts as zero.
ROUNDING_TOLERANCE = 1e-9


def normalize(p) -> np.ndarray:
    """Return nonnegative weights divided by their positive sum."""
    p = np.asarray(p, dtype=float)
    if (p < 0).any():
        raise ValueError("probabilities must be non-negative")
    total = p.sum()
    if total <= 0:
        raise ValueError("cannot normalize: all mass is zero")
    return p / total


def posterior(prior, likelihood) -> np.ndarray:
    """P(m | z) proportional to P(a | m, z) * P(m), over one list of hypotheses."""
    prior, likelihood = np.asarray(prior, float), np.asarray(likelihood, float)
    if prior.shape != likelihood.shape:
        raise ValueError("prior and likelihood must have the same shape")
    return normalize(prior * likelihood)


def mixture(posteriors, weights) -> np.ndarray:
    """P(m | x) = sum_k w_k P(m | z_k): average over weighted scene readings."""
    posteriors = np.asarray(posteriors, float)
    w = normalize(weights)
    if posteriors.ndim != 2 or posteriors.shape[0] != w.shape[0]:
        raise ValueError("need one posterior row per weight")
    return w @ posteriors


def rating_scale(answers, questions, queries):
    """Convert mixed scale answers for distribution questions to unit mass.

    A weight below zero by at most ROUNDING_TOLERANCE counts as zero; a larger negative weight raises ValueError.
    """
    if answers is None:
        return None
    result = answers.copy()
    minima = {q["tag"]: q["min"] for q in queries}
    for _, _, tags, scale in questions:
        if scale is None:
            if any(answers[tag] is None for tag in tags):
                result.update(dict.fromkeys(tags))
                continue
            weights = [answers[tag] - minima[tag] for tag in tags]
            weights = [0.0 if -ROUNDING_TOLERANCE <= weight < 0 else weight for weight in weights]
            if sum(weights) <= 0:
                return None
            result.update(zip(tags, normalize(weights).tolist(), strict=True))
    return result


def value_scores(marginal_likelihoods, costs, cost_weight):
    """Return V(R) = log P(a | R) - cost_weight * C(R) per format and exp(V(R)) renormalized over the formats."""
    values = np.log(np.asarray(marginal_likelihoods, float)) - cost_weight * np.asarray(costs, float)
    return values, normalize(np.exp(values - values.max()))
