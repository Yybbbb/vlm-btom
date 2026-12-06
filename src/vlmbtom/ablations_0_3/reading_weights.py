"""Components 2-3's ablations: reading weights from a check, in place of the main model's equal reading weights.

- rule_check (component 2): the VLM writes each trial's rules from its environment (the first reading with valid key
  steps, before the agent acts) and answers them for each reading (rule_check.py, key_steps.py);
- picture_agreement (component 3): each reading's determined values as claims judged against the pictures;
- whole_reading_match (component 3): whether each reading's whole text matches the pictures, P(Yes);
- behaviour_explanation: each reading's P(a | z), the marginal likelihood at gamma = 1 of the main model's own
  component 6 records; no requests.
A check with stated answers gives the weightings <check>_<counting>_eps_<epsilon> (reweighting.check_weightings); the
whole-reading match and behaviour weighting one each. With the rule check and a component 3 check run together, their
combinations weight a reading by the product of its two weights (reweighting.rule_check_combinations), no requests.

Each weighting mixes a format's readings again (reweighting.reweighted) and recomputes components 7-8 with the main
model's code (all_formats_mixed, gamma = 1), so a row differs from the main model in the reading weights alone; the
row is named as its weighting. A reading without a check result has no weight in that row; it is never given a
neutral one. The checks ask about the readings of the main model's run_task run, every trial (every_trial: picture
agreement and the whole-reading match skip no trial), at the position of the ablation's stage with the task, trial,
format and each reading's index in run_task.
"""
from typing import NamedTuple

from vlmbtom.ablations_4_7.saved import bayesian_rows, readings
from vlmbtom.commands.infer_mental_states import CANDIDATE_ORDER
from vlmbtom.commands.run_task import TASKS
from vlmbtom.readouts.inputs import stimulus
from vlmbtom.results import load_representations

from . import key_steps, picture_agreement, rule_check, whole_reading_match
from .reweighting import (COUNTINGS, EPSILONS, answer_counts, behaviour_weighting, check_weightings, match_weighting,
                          mixture_weights, reweighted, rule_check_combinations)

# The checks that send requests, and the component 3 checks whose combination with the rule check adds rows.
CHECKS = ("rule_check", "picture_agreement", "whole_reading_match")
COMPONENT_3_CHECKS = ("picture_agreement", "whole_reading_match")


def weighting_names(ablation):
    """Return the rows (weightings) one ablation adds: a check, behaviour_explanation, or rule_check_and_<check>."""
    if ablation in ("whole_reading_match", "behaviour_explanation"):
        return (ablation,)
    if ablation == "rule_check_and_whole_reading_match":
        return tuple(f"rule_check_{c}_eps_{e:g}_and_whole_reading_match" for c in COUNTINGS for e in EPSILONS)
    if ablation.startswith("rule_check_and_"):
        check = ablation.removeprefix("rule_check_and_")
        return tuple(f"rule_check_and_{check}_{c}_eps_{e:g}" for c in COUNTINGS for e in EPSILONS)
    return tuple(f"{ablation}_{c}_eps_{e:g}" for c in COUNTINGS for e in EPSILONS)


class Inputs(NamedTuple):
    """What the checks ask about, per trial, in the order of the main model's trials (or of a pilot's)."""

    ids: list
    headers: list       # the instruction text without its pictures
    stimuli: list       # the trial's pictures, labelled and captioned as in the reading request
    readings: list      # format -> the reading texts, in the order of the main model's records
    indices: list       # format -> each reading's index in run_task
    records: list       # format -> each reading's record
    formats: list       # format -> the format
    pictures: list      # the number of pictures
    names: list         # the formats


def inputs(main, chosen=None):
    """Return the checks' inputs for the main model's trials, or for the trials at the indices chosen (a pilot)."""
    saved = readings(main)
    names = list(saved.texts)
    representations = load_representations(main.folder, format_candidates=names)
    module = TASKS[main.task].representation
    trials = main.data["trials"]
    chosen = range(len(main.ids)) if chosen is None else chosen

    def by_format(field):
        return [{name: representations.get(trials[i]["id"], {}).get(field, {}).get(f"format_choice/{name}", [])
                 for name in names} for i in chosen]

    return Inputs(ids=[main.ids[i] for i in chosen], headers=[saved.headers[i] for i in chosen],
                  stimuli=[stimulus(trials[i], module) for i in chosen],
                  readings=[{name: saved.texts[name][i] for name in names} for i in chosen],
                  indices=[{name: saved.indices[name][i] for name in names} for i in chosen],
                  records=by_format("records"),
                  formats=[{name: representations.get(trials[i]["id"], {}).get("formats", {}).get(
                      f"format_choice/{name}") for name in names} for i in chosen],
                  pictures=[len(trials[i]["images"]) for i in chosen], names=names)


def run_check(check, main, client, failures, chosen=None):
    """Ask the named check (CHECKS) about the main model's readings. Return its log weightings (per format, trial and
    reading) and its outputs (the check's records; the rule check also the trial environments)."""
    given = inputs(main, chosen)
    module = TASKS[main.task].representation
    position = dict(task=main.task)
    every_trial = [""] * len(given.ids)
    outputs = {}
    if check == "rule_check":
        environments = key_steps.trial_environments(
            client, given.ids, given.headers, given.names, CANDIDATE_ORDER, given.readings, given.indices,
            given.records, given.formats, module.AGENT, module.MOVES, module.STIMULUS, given.pictures, failures,
            position)
        outputs["environments"] = [dict(id=t, environment=e) for t, e in zip(given.ids, environments, strict=True)]
        records = rule_check.check_trials(client, given.ids, given.headers, environments, given.readings,
                                          given.indices, given.pictures, failures, position)
        weightings = check_weightings(check, answer_counts(records, given.names))
    elif check == "picture_agreement":
        records = picture_agreement.check_trials(client, given.ids, given.headers, given.stimuli, every_trial,
                                                 given.records, given.indices, given.formats, failures, position)
        weightings = check_weightings(check, answer_counts(records, given.names))
    elif check == "whole_reading_match":
        records = whole_reading_match.check_trials(client, given.ids, given.headers, given.stimuli, every_trial,
                                                   given.readings, given.indices, failures, position)
        weightings = {check: match_weighting(records, given.names)}
    else:
        raise ValueError(f"Unknown check {check}")
    outputs["checks"] = records
    return weightings, outputs


def weighted_rows(main, weightings, failures):
    """Return the row of every weighting ({weighting: one answer dict or None per trial}) and each reading's weight in
    it (reweighting.mixture_weights)."""
    rows, weights = {}, {}
    for weighting, log_weights in weightings.items():
        models = reweighted(main.models, log_weights)
        rows[weighting] = bayesian_rows(main, models, main.states, failures, weighting)
        weights[weighting] = mixture_weights(models, log_weights)
    return rows, weights


def check_ablation(check):
    """Return the computation of the ablation of the named check: (main, failures, client, indices) -> (rows or None
    for a pilot, outputs, log weightings)."""
    def compute(main, failures, client, indices=None):
        weightings, outputs = run_check(check, main, client, failures, indices)
        if indices is not None:
            return None, outputs, weightings
        rows, weights = weighted_rows(main, weightings, failures)
        return rows, dict(outputs, reading_weights=weights), weightings
    return compute


def behaviour_explanation(main, failures, client=None, indices=None):
    """Return the behaviour-weighting row, its reading weights and its log weights. No requests."""
    weightings = {"behaviour_explanation": behaviour_weighting(main.models)}
    rows, weights = weighted_rows(main, weightings, failures)
    return rows, dict(reading_weights=weights), weightings


def combinations(main, weightings, check, failures, paired=None):
    """Return the rows of the rule check combined with the component 3 check named check (both in weightings), their
    reading weights and their log weights; paired as reweighting.rule_check_combinations. No requests."""
    combined = rule_check_combinations(weightings, check, paired)
    rows, weights = weighted_rows(main, combined, failures)
    return rows, dict(reading_weights=weights), combined
