"""Bayesian updates, weighted mixtures and response-scale conversions."""
import numpy as np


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


def mix_answers(rows, weights):
    """Average scale answers over available positive-weight rows."""
    kept = [(row, w) for row, w in zip(rows, weights, strict=True) if row is not None and w > 0]
    if not kept:
        return None
    tags = list(kept[0][0])
    values = mixture([[row[tag] for tag in tags] for row, _ in kept], [w for _, w in kept])
    return dict(zip(tags, values.tolist(), strict=True))


def rating_scale(answers, questions, queries):
    """Convert mixed scale answers for distribution questions to unit mass."""
    if answers is None:
        return None
    result = answers.copy()
    minima = {q["tag"]: q["min"] for q in queries}
    for _, _, tags, scale in questions:
        if scale is None:
            weights = [answers[tag] - minima[tag] for tag in tags]
            if sum(weights) <= 0:
                return None
            result.update(zip(tags, normalize(weights).tolist(), strict=True))
    return result
