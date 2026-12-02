"""Reading weights of the ablations of components 2-3, replacing the model's equal weights offline.

A check whose answers are stated yes/no gives a reading n answers, v of them "no" (a rule broken). Its weight is
epsilon ** v by count, or epsilon ** (v / n) by share (1 when n = 0), at every epsilon in EPSILONS. Behaviour
weighting gives a reading its P(a | z), the marginal likelihood at gamma = 1. A reading without a result has no
weight in that ablation's rows; it is never given a neutral one. Weights are kept as logarithms, since
0.01 ** v underflows to zero for a few hundred answers, and renormalized over a format's readings in the trial.
"""
import math

from ..inference import normalize
from .key_steps import mixed

EPSILONS = (0.5, 0.1, 0.01)
COUNTINGS = ("by_count", "by_share")


def log_check_weight(broken, answered, counting, epsilon):
    """Return the log weight of a reading with answered stated answers, broken of them "no"."""
    if counting == "by_count":
        return broken * math.log(epsilon)
    return broken / answered * math.log(epsilon) if answered else 0.0


def check_weightings(check, counts):
    """Return the log weights of every counting rule and epsilon, named <check>_<counting>_eps_<epsilon>.

    counts holds, per format, trial and reading, (v, n) or None for a reading without a check result.
    """
    return {f"{check}_{counting}_eps_{epsilon:g}": {
        name: [[None if count is None else log_check_weight(*count, counting, epsilon) for count in readings]
               for readings in rows] for name, rows in counts.items()}
        for counting in COUNTINGS for epsilon in EPSILONS}


def behaviour_weighting(models):
    """Return the log of each reading's P(a | z), as saved at gamma = 1 (None for a reading without one)."""
    def logs(model):
        if model is None:
            return []
        return [None if r["marginal_likelihood"] is None else math.log(r["marginal_likelihood"])
                for r in model[0]["readings"]]

    return {name: [logs(model) for model in rows] for name, rows in models.items()}


def reweighted(models, log_weights):
    """Return models with each format's readings weighted by log_weights and mixed again (key_steps.mixed).

    log_weights holds, per format, trial and reading, a log weight or None. The readings with a posterior and a log
    weight get exp(log weight - their largest), renormalized to sum to one; every other reading gets weight 0 and
    is left out. A format without such a reading has no posterior in the trial.
    """
    return {name: [None if model is None else mixed(_weighted(model[0]["readings"], logs))
                   for model, logs in zip(rows, log_weights[name], strict=True)] for name, rows in models.items()}


def _weighted(records, logs):
    usable = [k for k, (record, log) in enumerate(zip(records, logs, strict=True))
              if record["posterior"] is not None and log is not None]
    weights = [0.0] * len(records)
    if usable:
        top = max(logs[k] for k in usable)
        for k, weight in zip(usable, normalize([math.exp(logs[k] - top) for k in usable]), strict=True):
            weights[k] = float(weight)
    return [dict(record, weight=weight) for record, weight in zip(records, weights, strict=True)]


def mixture_weights(models):
    """Return each reading's weight in reweighted models, per format and trial (None for a reading left out)."""
    return {name: [None if model is None else [r["weight"] if r["weight"] > 0 else None
                                               for r in model[0]["readings"]] for model in rows]
            for name, rows in models.items()}
