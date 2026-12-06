"""Component 5's ablation: the VLM's written prior replaced by the uniform prior, the original papers' prior.

Every state gets 1 / number of states; the states, component 6's saved records and components 7-8 are the main
model's, so the row differs from the main model in the prior alone. No requests.
"""
from vlmbtom.readouts.likelihood import with_priors

from .saved import bayesian_rows


def uniform(states):
    """Return states with the uniform prior."""
    return [dict(state, prior=1 / len(states)) for state in states]


def equal_prior(main, failures):
    """Return the main model's row with the uniform prior: one answer dict (or None) per trial."""
    states = uniform(main.states)
    models = with_priors(main.models, [state["prior"] for state in states])
    return bayesian_rows(main, models, states, failures, "equal_prior")
