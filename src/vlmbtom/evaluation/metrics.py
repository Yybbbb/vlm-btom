"""Participant means, split-half sampling and reliability correction."""

import numpy as np


def participant_means(ratings):
    """Average ratings along the participant axis, returning NaN for entirely unanswered items."""
    count = np.isfinite(ratings).sum(axis=0)
    return np.divide(np.nansum(ratings, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)


def participant_orders(count, n_splits, seed):
    """Yield a reproducible participant permutation for each split."""
    rng = np.random.default_rng(seed)
    for _ in range(n_splits):
        yield rng.permutation(count)


def participant_halves(ratings, n_splits, seed):
    """Yield paired item means for n_splits random participant partitions of ratings using seed."""
    cut = len(ratings) // 2
    for order in participant_orders(len(ratings), n_splits, seed):
        yield participant_means(ratings[order[:cut]]), participant_means(ratings[order[cut:]])


def corrected_correlation(correlation):
    """Return the Spearman–Brown correction of a split-half correlation."""
    return 2 * correlation / (1 + correlation)
