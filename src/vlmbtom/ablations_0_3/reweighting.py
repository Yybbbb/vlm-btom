"""Reading weights of the ablations of components 2-3, replacing the model's equal weights offline.

A check whose answers are stated yes/no (the rule check, picture agreement) gives a reading n answers, v of them
"no". Its weight is epsilon ** v by count, or
epsilon ** (v / n) by share (1 when n = 0), at every epsilon in EPSILONS. The whole-reading match gives a reading its
P(Yes); behaviour weighting its P(a | z), the marginal likelihood at gamma = 1. With the rule check and a component 3
check both on, their combination weights a reading by the product of its two weights (rule_check_combinations). A
reading without a result has no weight in that ablation's rows; it is never given a neutral one. Weights are kept as
logarithms, since 0.01 ** v underflows to zero for a few hundred answers, and renormalized over a format's readings in
the trial from their differences to the largest, which therefore never underflows; a reading far below the largest
can still get weight 0.0, too small to represent.
"""
import math

from vlmbtom.inference import normalize
from vlmbtom.readouts.likelihood import mixed

EPSILONS = (0.5, 0.1, 0.01)
COUNTINGS = ("by_count", "by_share")


def answer_counts(records, names):
    """Return, per format, trial and reading, (v, n) from the records of a check with stated answers, or None for a
    reading without a result (v is None)."""
    return {name: [[None if r["broken"] is None else (r["broken"], r["answered"]) for r in record["readings"][name]]
                   for record in records] for name in names}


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


def rule_check_combinations(weightings, check, paired=None):
    """Return the rule check's weightings combined with those of the component 3 check named check, both in
    weightings: per format, trial and reading the sum of the two log weights (the product of the weights), None for a
    reading without a result in either.

    Matching weightings only: a check with stated answers pairs by count with by count and by share with by share at
    the same epsilon (rule_check_and_<check>_<counting>_eps_<epsilon>); the whole-reading match pairs its P(Yes) with
    each of the rule check's six (rule_check_<counting>_eps_<epsilon>_and_whole_reading_match). Six either way. With
    paired (weightings of check without counting or epsilon, as render and compare's), each of them pairs with each of
    the rule check's six (rule_check_<counting>_eps_<epsilon>_and_<weighting>).
    """
    combined = {}
    for counting in COUNTINGS:
        for epsilon in EPSILONS:
            rule = f"rule_check_{counting}_eps_{epsilon:g}"
            if paired is not None:
                for weighting in paired:
                    combined[f"{rule}_and_{weighting}"] = _product(weightings[rule], weightings[weighting])
            elif check == "whole_reading_match":
                combined[f"{rule}_and_{check}"] = _product(weightings[rule], weightings[check])
            else:
                combined[f"rule_check_and_{check}_{counting}_eps_{epsilon:g}"] = _product(
                    weightings[rule], weightings[f"{check}_{counting}_eps_{epsilon:g}"])
    return combined


def _product(first, second):
    return {name: [[None if a is None or b is None else a + b for a, b in zip(one, other, strict=True)]
                   for one, other in zip(rows, second[name], strict=True)] for name, rows in first.items()}


def behaviour_weighting(models):
    """Return the log of each reading's P(a | z), as saved at gamma = 1 (None for a reading without one)."""
    def logs(model):
        if model is None:
            return []
        return [None if r["marginal_likelihood"] is None else math.log(r["marginal_likelihood"])
                for r in model[0]["readings"]]

    return {name: [logs(model) for model in rows] for name, rows in models.items()}


def match_weighting(records, names):
    """Return the log of each reading's P(Yes) from whole-reading match records (None for a reading without one)."""
    return {name: [[None if r["p_yes"] is None else math.log(r["p_yes"]) for r in record["readings"][name]]
                   for record in records] for name in names}


def reweighted(models, log_weights):
    """Return models with each format's readings weighted by log_weights and mixed again (likelihood.mixed).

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


def mixture_weights(models, log_weights):
    """Return each reading's weight in models reweighted by log_weights, per format and trial.

    None marks a reading left out: it has no result (no log weight) or no posterior. A reading in the mixture has its
    renormalized weight, 0.0 when that is too small to represent.
    """
    return {name: [None if model is None else
                   [r["weight"] if r["posterior"] is not None and log is not None else None
                    for r, log in zip(model[0]["readings"], logs, strict=True)]
                   for model, logs in zip(rows, log_weights[name], strict=True)]
            for name, rows in models.items()}
