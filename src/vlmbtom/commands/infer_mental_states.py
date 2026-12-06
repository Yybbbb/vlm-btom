"""Infer mental states with the main model (components 4-8) from the format readings of a run_task run.

The main model, as the group decided (Nov 28, 2026):
- components 4-5 and the state scores, once per task (readouts/mental_states.py): the VLM lists the variables and
  their levels, code enumerates the states, the VLM writes each level's share of the experiment's trials (the prior)
  and each level's score, each averaged over three runs; the result is archived per model and task;
- component 6 (readouts/likelihood.py), chosen with --likelihood (MAIN_LIKELIHOOD by default): yes_no, one yes/no
  question per state and reading, both option orders, P(Yes); joint_percent, one written request per reading listing
  every state, a percent per state; verbal_levels, one thinking request per reading, five named levels. The others can
  be added as controls;
- component 7: per reading, prior x (likelihood / its maximum) ** gamma, normalized; a format's readings mixed with
  equal weights and the five formats mixed with equal weights (all_formats_mixed); gamma = 1 (decided 2026-12-02);
  the ablation fitted_gamma adds each row with gamma fitted leave-one-trial-out over GAMMAS;
- component 8: each answer is the posterior's expected state score; distribution questions are normalized.
Controls are off by default (ABLATIONS); each adds rows beside the model's.
"""
import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from vlmbtom.commands import add_run_option, start_run
from vlmbtom.commands.run_task import TASKS, instruction_header
from vlmbtom.config import ROOT
from vlmbtom.evaluation.scoring import (CONSTANT_LABEL, paired_statistics, participant_targets, reference_rows, score,
                                        scope_tags)
from vlmbtom.readouts import (bayesian, forced_choice, free_text_predictive_check, key_steps, likelihood,
                               mental_states, picture_agreement, rule_check, structured_predictive_check,
                               whole_reading_match)
from vlmbtom.readouts.inputs import stimulus
from vlmbtom.readouts.reweighting import (answer_counts, behaviour_weighting, check_weightings, match_weighting,
                                          mixture_weights, reweighted, rule_check_combinations)
from vlmbtom.representation.format_choice.proposer import CANDIDATES
from vlmbtom.inference import rating_scale, value_scores
from vlmbtom.results import load_representations, rating_agreement_file, run_folder, save, save_text, trial_folder
from vlmbtom.vlm.client import VLMClient, ordered_map

# Component 7's likelihood sharpness: the main model uses gamma = 1; the ablation fitted_gamma adds every row with the
# gamma fitted leave-one-trial-out over GAMMAS (by the mean of question_fits, 1 - MAE / scale span).
REFERENCE_GAMMA = 1
GAMMAS = (REFERENCE_GAMMA, 2, 4, 8, 16)
CANDIDATE_ORDER = ("everything", "predicates", "scene_graph", "positions", "grid")
ROW = "bayesian"
FITTED = "_fitted_gamma"
MIXED = "all_formats_mixed"
# The main model's row: the five formats mixed with equal weights, gamma = 1.
MAIN_ROW = f"format_choice/{MIXED}/{ROW}"
# Cost weights of the value score V(R) = log P(a | R) - lambda * C(R), an ablation; lambda = 0 weights the formats by
# the sum of prior x likelihood.
COST_WEIGHTS = (0, 0.01, 0.03, 0.1, 0.3, 1)
VALUE_SELECTIONS = tuple(f"{kind}_lambda_{weight:g}" for weight in COST_WEIGHTS
                         for kind in ("value_weighted", "best_by_value"))
RATING_AGREEMENT = "chosen_by_rating_agreement"
# Ablations, off by default. Other ways to combine or choose the formats (rows beside all_formats_mixed); controls
# of components 5, the state scores and 6 (every row again under the control's prefix); reading weights in place of
# the equal ones (every row again under the weighting's prefix).
FORMAT_CHOICE_ABLATIONS = ("value_score", "rating_agreement")
GAMMA_ABLATIONS = ("fitted_gamma",)
# Component 6's methods: the main model uses one (--likelihood); each other one can be added as a control.
LIKELIHOODS = {"yes_no": likelihood.rate, "joint_percent": likelihood.rate_joint,
               "joint_percent_thinking": likelihood.rate_joint_thinking, "verbal_levels": likelihood.rate_verbal}
# joint_percent writes numbers, so thinking follows the global switch VLM_THINKING; yes_no reads one token's letter
# probabilities and never thinks; joint_percent_thinking (a control) is joint_percent with thinking always on;
# verbal_levels repeats the original version's thinking request and always thinks.
MAIN_LIKELIHOOD = "joint_percent"
# no_behaviour_as_prior gives the main likelihood's readings that do not show the behaviour (joint_percent's
# shows_behaviour false) equal likelihoods, posterior = prior, instead of leaving them out; no requests.
MODEL_CONTROLS = ("equal_prior", "no_behaviour_as_prior", "state_scores_by_probability", *LIKELIHOODS)
PREDICTIVE_CHECKS = (*structured_predictive_check.CHECKS, *free_text_predictive_check.CHECKS)
READING_WEIGHT_ABLATIONS = ("rule_check", "picture_agreement", "whole_reading_match", *PREDICTIVE_CHECKS,
                            "behaviour_explanation")
ABLATIONS = (*FORMAT_CHOICE_ABLATIONS, *GAMMA_ABLATIONS, *MODEL_CONTROLS, *READING_WEIGHT_ABLATIONS)
# The component 3 checks: with the rule check also on, each adds the rows of their combination.
COMPONENT_3_CHECKS = ("picture_agreement", "whole_reading_match", *PREDICTIVE_CHECKS)


def reading_weights(record, key):
    """Return the equal weight of each valid reading of one format in a trial's saved record."""
    count = len(record.get('readings', {}).get(key, []))
    return [1 / count for _ in range(count)]


def question_fits(row, observed, questions):
    """Return one fit per question of row, over the tags where both row and observed have values."""
    scores = []
    for _, _, tags, scale in questions:
        span = scale[1] - scale[0] if scale else 1
        errors = [abs(row[tag] - observed[tag]) / span for tag in tags
                  if row[tag] is not None and isfinite(observed[tag])]
        if errors:
            scores.append(1 - mean(errors))
    return scores


def fit_other_trials(predictions, observed, questions):
    """For each trial, return the gamma of predictions (gamma -> rows) whose rows fit the other trials' observed
    means best, by the mean of question_fits; None when no other trial has a prediction. Ties go to the smaller gamma."""
    fits = {g: [question_fits(row, truth, questions) if row else []
                for row, truth in zip(rows, observed, strict=True)] for g, rows in predictions.items()}
    selected = []
    for i in range(len(observed)):
        scores = {g: [v for j, values in enumerate(rows) if j != i for v in values] for g, rows in fits.items()}
        selected.append(max((g for g in scores if scores[g]), key=lambda g: mean(scores[g]), default=None))
    return selected


def format_coverage(ids, values):
    missing = {t: [name for name, rows in values.items() if rows[i] is None] for i, t in enumerate(ids)}
    return dict(unavailable_by_trial=missing,
                counts=dict(Counter(name for absent in missing.values() for name in absent)))


def format_models(client, rate, ids, headers, names, weights, readings, indices, states, agent, failures, method,
                  position):
    """Run component 6 (rate: one of LIKELIHOODS) for every format and trial, asked at position (the task and the
    likelihood method) with each trial and format; indices holds each reading's index in run_task.

    Return, per format, one model per trial (None when the format has no reading in the trial)."""
    jobs = [(name, i) for name in names for i in range(len(ids)) if weights[name][i]]

    def infer(job):
        name, i = job
        texts = [dict(weight=w, text=readings[i][name][j], index=indices[i][name][j])
                 for j, w in enumerate(weights[name][i])]
        issues = []
        return rate(client, headers[i], texts, states, agent, issues, dict(position, trial=ids[i], format=name)), issues

    models = {name: [None] * len(ids) for name in names}
    for (name, i), (model, issues) in zip(jobs, ordered_map(client, infer, jobs), strict=True):
        models[name][i] = model
        failures.extend(dict(issue, trial=ids[i], candidate=name, method=method) for issue in issues)
    return models


def value_choices(models, costs):
    """Score each available format of one trial by V(R) for every cost weight.

    models maps format names to the trial's model (or None); costs maps them to entry counts.
    Return P(a | R), C(R), and per weight V(R), the renormalized exp(V(R)) and the best format
    (ties go to fewer entries, then the name).
    """
    available = [name for name, model in models.items() if model is not None and model[0]['posterior'] is not None]
    result = dict(formats={name: dict(marginal_likelihood=models[name][0]['marginal_likelihood'], cost=costs[name])
                           for name in available}, cost_weights={})
    if not available:
        return result
    for weight in COST_WEIGHTS:
        values, mass = value_scores([models[n][0]['marginal_likelihood'] for n in available],
                                    [costs[n] for n in available], weight)
        value = dict(zip(available, values.tolist(), strict=True))
        result['cost_weights'][f'{weight:g}'] = dict(
            values=value, weights=dict(zip(available, mass.tolist(), strict=True)),
            best=min(available, key=lambda n: (-value[n], costs[n], n)))
    return result


def trial_values(models, costs, ids):
    """Return each trial's value choices (value_choices) from the formats' models and entry counts."""
    return [dict(id=t, **value_choices({name: rows[i] for name, rows in models.items()}, costs[i]))
            for i, t in enumerate(ids)]


def predict(models, states, values, ids, coverage, convert, selections, rating_choices=None, prefix='',
            gammas=GAMMAS, failures=None):
    """Predict every row of selections at each of gammas; return {prefix + selection: {gamma: rows}}.

    states is the task's one group of states. all_formats_mixed gives each format with a posterior in the trial
    equal mass; a format name is that format alone; value rows weight the formats by exp(V(R)) or take the best,
    from values (P(a | R) at gamma = 1 for every gamma); chosen_by_rating_agreement takes the format rating_choices
    names for the trial. A row without such a posterior has no prediction for the trial, except that a trial with no
    usable reading in any format is predicted from the prior in every row, so that every trial is scored; each such
    trial is logged in failures as prior_fallback.
    """
    prior = [np.asarray([state['prior'] for state in states])]
    grids = {selection: {} for selection in selections}
    for gamma in gammas:
        by_form = {name: [bayesian.format_posteriors(model, [states], gamma) if model else None for model in rows]
                   for name, rows in models.items()}
        if gamma == REFERENCE_GAMMA:
            coverage[prefix + ROW] = format_coverage(ids, by_form)
        for selection in selections:
            rows = []
            for i in range(len(ids)):
                weights = None
                if selection == MIXED:
                    included = [n for n in by_form if by_form[n][i] is not None]
                elif selection == RATING_AGREEMENT:
                    chosen = rating_choices[i]
                    included = [chosen] if chosen in by_form and by_form[chosen][i] is not None else []
                elif selection in models:
                    included = [selection] if by_form[selection][i] is not None else []
                else:
                    kind, weight = selection.split('_lambda_')
                    choice = values[i]['cost_weights'].get(weight)
                    if choice is None:
                        included = []
                    elif kind == 'best_by_value':
                        included = [choice['best']]
                    else:
                        included = list(choice['weights'])
                        weights = [choice['weights'][n] for n in included]
                answers = bayesian.posterior_answers([by_form[n][i] for n in included], [states], weights)
                if answers is None and all(by_form[n][i] is None for n in by_form):
                    answers = bayesian.posterior_answers([prior], [states])
                    if failures is not None and gamma == REFERENCE_GAMMA:
                        failures.append(dict(kind='prior_fallback', trial=ids[i], method=f'{prefix}{selection}/{ROW}',
                                             reason='no usable reading: predicted from the prior'))
                rows.append(convert(f'{prefix}{selection}/{ROW}', i, answers, gamma))
            grids[selection][gamma] = rows
    return {prefix + selection: grid for selection, grid in grids.items()}


def baseline_ratings(folder, task, ids, ratings_file=None):
    """Return the VLM-alone row (frames/forced_choice) for ids from run_task's ratings.json in folder, or ratings_file.

    The model does not need it: when run_task skipped the baseline (--skip-baseline) the row is left out and {} is
    returned. A ratings_file named explicitly must hold it.
    """
    path = ROOT / ratings_file if ratings_file else folder / 'ratings.json'
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run run_task {task} first.")
    existing = json.loads(path.read_text())
    if 'frames/forced_choice' not in existing['ratings']:
        if ratings_file:
            raise ValueError(f"Missing frames/forced_choice in {path}.")
        print(f"No VLM-alone baseline in {path}: inferring without it.", flush=True)
        return {}
    index = {trial: i for i, trial in enumerate(existing['ids'])}
    return {'frames/forced_choice': [existing['ratings']['frames/forced_choice'][index[t]] for t in ids]}


def rating_agreement_choices(folder, task, ids):
    """Return the format run_task's rating-agreement rule chose for each of ids (None where it chose none)."""
    path = rating_agreement_file(folder)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run run_task {task} with --ablations rating_agreement.")
    chosen = {row['id']: row['chosen'] for row in json.loads(path.read_text())}
    missing = [t for t in ids if t not in chosen]
    if missing:
        raise ValueError(f"{path} has no choice for trials {missing}")
    return [chosen[t] for t in ids]


def output_name(likelihood_method):
    """Return the inference folder name: mental_states for the default likelihood, else mental_states_<method>, so
    that a run with another main likelihood does not overwrite the default one."""
    return "mental_states" if likelihood_method == MAIN_LIKELIHOOD else f"mental_states_{likelihood_method}"


def task_states_file(task, model):
    """Return the archive of a task's states (components 4-5 and the state scores) for model, shared by every run."""
    return run_folder(task, model) / 'task_states.json'


def run(task, candidates, client, *, trial_ids=None, output_dir=None, ratings_file=None, ablations=(),
        likelihood_method=MAIN_LIKELIHOOD):
    """Infer mental states with the main model on every trial of task (or trial_ids) from the readings of the given
    formats, and add the rows of the named ablations (ABLATIONS).

    value_score and rating_agreement add other ways to combine or choose the formats (rating_agreement reads the
    per-trial choices run_task saved). equal_prior and state_scores_by_probability add every row again
    with uniform priors or with state scores read from option probabilities; a likelihood name (LIKELIHOODS) other
    than likelihood_method adds every row again with that component 6.
    The reading-weight ablations add every row again with other reading weights: rule_check asks for each trial's
    rules (from the environment its readings' key steps give) and each reading's answers, picture_agreement asks each
    reading's claims against the pictures, whole_reading_match asks whether each reading matches the pictures, the
    structured predictive checks ask each reading's predicted values per step or rolled forward and whether the
    pictures show them, the free-text predictive checks ask for a description of each later picture and whether the
    picture matches it, behaviour_explanation needs no request; with rule_check and a component 3 check both on,
    every row also with the product of their weights, no request. With trial_ids, read the readings that run_task
    wrote for the same trial selection; gamma is then fitted on those trials only. The predictive checks are refused
    for a task with a trial of one picture. Once the ablations, trial IDs, saved readings and ratings files are
    checked, print the client's run name and save it with the outputs (start_run).
    """
    unknown = set(ablations) - set(ABLATIONS)
    if unknown:
        raise ValueError(f"Unknown ablations {sorted(unknown)}")
    if likelihood_method not in LIKELIHOODS:
        raise ValueError(f"Unknown likelihood {likelihood_method}")
    if likelihood_method in ablations:
        raise ValueError(f"{likelihood_method} is the main likelihood; it cannot also be a control")
    config = TASKS[task]
    module = config.representation
    if not hasattr(module, "AGENT"):
        raise ValueError(f"{task} names no agent whose mental state the model infers")
    data = config.loader.load(task)
    if trial_ids is not None:
        requested = set(map(str, trial_ids))
        trials = [trial for trial in data["trials"] if str(trial["id"]) in requested]
        missing = requested - {str(trial["id"]) for trial in trials}
        if missing or not trials:
            raise ValueError(f"Unknown trial IDs: {sorted(missing)}")
        data = dict(data, trials=trials)
    predictive = [check for check in PREDICTIVE_CHECKS if check in ablations]
    if predictive and any(len(trial['images']) < 2 for trial in data['trials']):
        raise ValueError(f"The predictive check ({', '.join(predictive)}) does not apply to {task}: it needs trials "
                         "of several pictures")
    queries = data['queries']
    groups = data.get('groups', [])
    agent = module.AGENT
    # These requests are parts of the model: the instruction text without its pictures.
    prefix = instruction_header(data, config.introduction, with_pictures=False)
    questions = list(forced_choice.choices(queries, groups))
    ids = [trial['id'] for trial in data['trials']]
    folder = run_folder(task, client.model_id)
    source = trial_folder(folder, trial_ids)
    out = trial_folder(ROOT / output_dir if output_dir else folder / output_name(likelihood_method), trial_ids)
    names = sorted(candidates, key=CANDIDATE_ORDER.index)
    try:
        representations = load_representations(source, format_candidates=names)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Run run_task to write missing saved readings for {client.model_id} under {source}: {error.filename}") from None
    ratings = baseline_ratings(source, task, ids, ratings_file)
    rating_choices = rating_agreement_choices(source, task, ids) if 'rating_agreement' in ablations else None
    start_run(out, client.run)
    tags = [q['tag'] for q in queries]
    human = config.loader.human(task)
    _, means = participant_targets(data, human)
    observed = [dict(zip(tags, row, strict=True)) for row in means]
    failures, coverage, sharpness, likelihoods, extra = [], {}, {}, {}, {}
    headers = [forced_choice.header(t['instructions'], config.introduction) if t.get('instructions') else prefix
               for t in data['trials']]
    stimuli = [stimulus(t, module) for t in data['trials']]
    pictures = [len(t['images']) for t in data['trials']]
    weights = {}
    for name in names:
        key = f'format_choice/{name}'
        weights[name] = [reading_weights(representations.get(t, {}), key) for t in ids]
        for t in ids:
            for dropped in representations.get(t, {}).get('dropped', {}).get(key, []):
                failures.append(dict(kind='dropped_reading', trial=t, candidate=name, **dropped))
    readings = [{name: representations.get(t, {}).get('readings', {}).get(f'format_choice/{name}', [])
                 for name in names} for t in ids]
    records = [{name: representations.get(t, {}).get('records', {}).get(f'format_choice/{name}', [])
                for name in names} for t in ids]
    # Each valid reading's index in run_task (0 to k - 1, counting dropped readings): its positions' reading.
    indices = [{name: representations.get(t, {}).get('reading_indices', {}).get(f'format_choice/{name}', [])
                for name in names} for t in ids]
    formats = [{name: representations.get(t, {}).get('formats', {}).get(f'format_choice/{name}')
                for name in names} for t in ids]

    def convert(row, i, answers, gamma=None):
        result = rating_scale(answers, questions, queries)
        if answers is not None and result is None:
            failures.append(dict(kind='zero_distribution_mass', trial=ids[i], method=row, gamma=gamma))
        return result

    # Components 4-5 and the state scores, once per task (archived), then component 6 per state and reading.
    task_states = mental_states.prepare(client, prefix, queries, groups, agent, task_states_file(task, client.model_id),
                                        dict(task=task))
    states = task_states['states']
    failures.extend(dict(issue, kind='state_score_check', check=issue['kind']) for issue in task_states['checks'])
    models = format_models(client, LIKELIHOODS[likelihood_method], ids, headers, names, weights, readings, indices,
                           states, agent, failures, ROW, dict(task=task, likelihood=likelihood_method))
    if likelihood_method.startswith('joint_percent'):
        extra[f'{likelihood_method}_checks'] = likelihood.joint_checks(models)
    for name, rows in models.items():
        likelihoods[f'format_choice/{name}/{ROW}'] = rows
    costs = [{name: len(formats[i][name]['entries']) for name in names if formats[i][name] is not None}
             for i in range(len(ids))]
    if rating_choices is not None:
        for t, chosen in zip(ids, rating_choices, strict=True):
            if chosen is None:
                failures.append(dict(kind='no_rating_agreement_choice', trial=t,
                                     reason='no format had a valid rated reading'))
            elif chosen not in models:
                failures.append(dict(kind='rating_agreement_choice_not_inferred', trial=t, candidate=chosen,
                                     reason='the chosen format is not among --candidates'))
    selections = [MIXED, *names]
    if 'value_score' in ablations:
        selections += VALUE_SELECTIONS
    if 'rating_agreement' in ablations:
        selections.append(RATING_AGREEMENT)
    value_rows = 'value_score' in ablations

    # Every variant recomputes all selections: the model, its controls and its reading weightings.
    variants = {'': (models, states)}
    if 'equal_prior' in ablations:
        uniform = [dict(state, prior=1 / len(states)) for state in states]
        variants['equal_prior/'] = (likelihood.with_priors(models, [s['prior'] for s in uniform]), uniform)
    if 'no_behaviour_as_prior' in ablations:
        variants['no_behaviour_as_prior/'] = (likelihood.no_behaviour_as_prior(models, [s['prior'] for s in states]),
                                              states)
    if 'state_scores_by_probability' in ablations:
        answers, issues = mental_states.probability_scores(client, prefix, queries, states, agent, dict(task=task))
        failures.extend(dict(issue, kind='missing_probability_score') for issue in issues)
        extra['probability_scores'] = [dict(state=s['state'], answers=a) for s, a in zip(states, answers, strict=True)]
        if issues:
            failures.append(dict(kind='no_probability_score_rows', reason=f'{len(issues)} answer(s) missing'))
        else:
            variants['state_scores_by_probability/'] = (
                models, [dict(state, answers=a) for state, a in zip(states, answers, strict=True)])
    for method, rate in LIKELIHOODS.items():
        if method in ablations:
            control = format_models(client, rate, ids, headers, names, weights, readings, indices, states, agent,
                                    failures, method, dict(task=task, likelihood=method))
            extra[method] = {f'format_choice/{name}/{ROW}': rows for name, rows in control.items()}
            if method.startswith('joint_percent'):
                extra[f'{method}_checks'] = likelihood.joint_checks(control)
            variants[f'{method}/'] = (control, states)

    weightings, checks = {}, {}
    # Picture agreement, the whole-reading match and the predictive checks use a trial's environment only to skip a
    # trial without one; every trial has the task's states, so none is skipped. The rule check writes its rules from
    # the environment, which its readings' key steps give.
    every_trial = [''] * len(ids)
    if 'rule_check' in ablations:
        environments = key_steps.trial_environments(client, ids, headers, names, CANDIDATE_ORDER, readings, indices,
                                                    records, formats, agent, module.MOVES, module.STIMULUS, pictures,
                                                    failures, dict(task=task))
        extra['environments'] = [dict(id=t, environment=e) for t, e in zip(ids, environments, strict=True)]
        checks['rule_check'] = rule_check.check_trials(client, ids, headers, environments, readings, indices,
                                                       pictures, failures, dict(task=task))
        weightings.update(check_weightings('rule_check', answer_counts(checks['rule_check'], names)))
    if 'picture_agreement' in ablations:
        checks['picture_agreement'] = picture_agreement.check_trials(client, ids, headers, stimuli, every_trial,
                                                                     records, indices, formats, failures,
                                                                     dict(task=task))
        weightings.update(check_weightings('picture_agreement', answer_counts(checks['picture_agreement'], names)))
    if 'whole_reading_match' in ablations:
        checks['whole_reading_match'] = whole_reading_match.check_trials(client, ids, headers, stimuli, every_trial,
                                                                         readings, indices, failures, dict(task=task))
        weightings['whole_reading_match'] = match_weighting(checks['whole_reading_match'], names)
    for check in structured_predictive_check.CHECKS:
        if check in ablations:
            checks[check] = structured_predictive_check.check_trials(
                client, check, ids, headers, stimuli, every_trial, records, indices, formats, module.STIMULUS, failures,
                dict(task=task))
            weightings.update(check_weightings(check, answer_counts(checks[check], names)))
    for check in free_text_predictive_check.CHECKS:
        if check in ablations:
            checks[check] = free_text_predictive_check.check_trials(
                client, check, ids, headers, stimuli, every_trial, records, indices, formats, module.STIMULUS, failures,
                dict(task=task))
            weightings.update(check_weightings(check, answer_counts(checks[check], names)))
    if 'behaviour_explanation' in ablations:
        weightings['behaviour_explanation'] = behaviour_weighting(models)
    if 'rule_check' in ablations:
        for check in COMPONENT_3_CHECKS:
            if check in ablations:
                weightings.update(rule_check_combinations(weightings, check))
    weighted = {}
    for weighting, log_weights in weightings.items():
        weighted_models = reweighted(models, log_weights)
        variants[f'{weighting}/'] = (weighted_models, states)
        weighted[weighting] = dict(weights=mixture_weights(weighted_models, log_weights))

    grids, values = {}, {}
    fitted = 'fitted_gamma' in ablations
    for prefix_name, (variant_models, variant_states) in variants.items():
        variant_values = trial_values(variant_models, costs, ids) if value_rows else None
        if value_rows:
            values[prefix_name.rstrip('/') or ROW] = variant_values
        grids.update(predict(variant_models, variant_states, variant_values, ids, coverage, convert, selections,
                             rating_choices, prefix_name, GAMMAS if fitted else (REFERENCE_GAMMA,), failures))
    for selection, predictions in grids.items():
        key = f'format_choice/{selection}/{ROW}'
        ratings[key] = predictions[REFERENCE_GAMMA]
        if fitted:
            selected = fit_other_trials(predictions, observed, questions)
            sharpness[key + FITTED] = selected
            ratings[key + FITTED] = [predictions[g][i] if g else None for i, g in enumerate(selected)]

    outputs = [('states', task_states), ('likelihoods', likelihoods), ('coverage', coverage),
               ('ratings', dict(ids=ids, main=MAIN_ROW, likelihood=likelihood_method, ratings=ratings))]
    if fitted:
        outputs.append(('sharpness', sharpness))
    if value_rows:
        outputs.append(('value', values))
    outputs.extend(extra.items())
    outputs.extend(checks.items())
    if weighted:
        outputs.append(('reading_weights', weighted))
    for key, value in outputs:
        save(out / f'{key}.json', value)
    aligned = {k: [row or dict.fromkeys(tags) for row in rows] for k, rows in ratings.items()}
    scores = score(out, data, human, aligned, failures, [])
    write_summary(out, data, means, aligned, scores)
    # The failure records, and the client's requests that failed every transport attempt, counted by reason.
    save(out / 'diagnostics.json',
         dict(failures=failures, requests=dict(transport_failures=client.stats.transport_failures)))
    if task_states['checks']:
        print(f"{len(task_states['checks'])} state-score check(s) to read in {out / 'states.json'} (checks)",
              flush=True)


def write_summary(out, data, means, ratings, scores):
    """Count coverage on all trials, then compute Wu outcome strata offline. summary.md lists the main model's row
    first and shows the constant row as Random, the proposal's floor."""
    tags = [q['tag'] for q in data['queries']]
    trials = data['trials']
    distributions = [g for g in data.get('groups', []) if g['kind'] == 'distribution']
    refs = reference_rows(dict(data, groups=distributions), [t['id'] for t in trials])
    series = {MAIN_ROW: ratings[MAIN_ROW]} if MAIN_ROW in ratings else {}
    series.update(ratings)
    series.update({name: [dict(zip(tags, row, strict=True)) for row in rows] for name, rows in refs.items()})
    strata = {}
    if data['task'] in ('wu1', 'wu2'):
        success = np.array([t['truth']['frames'][-1]['red'] == t['truth']['goal'] for t in trials])
        strata = {'fail r': ~success, 'success r': success}
    fields = ['Scope', 'Series', 'n', 'r', 'MAE', 'R² (= r²)', 'Trials without prediction', *strata]
    table = [fields, ['---'] * len(fields)]
    records = []
    for scope, summary in scores.items():
        cols = [tags.index(tag) for tag in scope_tags(data, scope)]
        target = means[:, cols]
        for name, rows in series.items():
            values = np.array([[row.get(tags[j]) for j in cols] for row in rows], dtype=float)
            available = np.isfinite(values)
            valid = available & np.isfinite(target)
            metrics = summary['metrics'].get(name, {})
            record = dict(scope=scope, series=name, n=int(valid.sum()), r=metrics.get('r', [None])[0],
                          mae=metrics.get('mae', [None])[0], r2=metrics.get('r2', [None])[0],
                          missing=int((~available.any(axis=1)).sum()))
            for label, mask in strata.items():
                keep = valid & mask[:, None]
                r = paired_statistics(values[keep], target[keep])[0] if keep.sum() >= 2 else np.nan
                record[label] = float(r) if np.isfinite(r) else None
            records.append(record)
            label = CONSTANT_LABEL if name == 'constant' else f'{name} (main model)' if name == MAIN_ROW else name
            table.append(['—' if v is None else f'{v:.4f}' if isinstance(v, float) else str(v)
                          for v in dict(record, series=label).values()])
    save(out / 'summary.json', records)
    save_text(out / 'summary.md', ''.join('| ' + ' | '.join(row) + ' |\n' for row in table))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('task', choices=TASKS)
    add_run_option(parser)
    parser.add_argument('--candidates', nargs='+', choices=CANDIDATES, default=CANDIDATES)
    parser.add_argument('--ablations', nargs='+', choices=ABLATIONS, default=(),
                        help='Add the rows of these ablations (off by default)')
    parser.add_argument('--likelihood', choices=LIKELIHOODS, default=MAIN_LIKELIHOOD,
                        help=f'Component 6 of the main model (default {MAIN_LIKELIHOOD}); results of another one go to '
                             'mental_states_<likelihood>')
    parser.add_argument('--trials', nargs='+', help='Restrict to named trial IDs, reading the run_task subset for them')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--ratings-file', type=Path, help='Frame baseline ratings (default: the run_task ratings.json)')
    args = parser.parse_args()
    if not hasattr(TASKS[args.task].representation, "AGENT"):
        parser.error(f"{args.task} names no agent whose mental state the model infers")
    client = VLMClient(run=args.run)
    folder = ROOT / args.output_dir if args.output_dir else run_folder(args.task, client.model_id) / output_name(args.likelihood)
    print(client.settings.banner(trial_folder(folder, args.trials)), flush=True)
    run(args.task, args.candidates, client, trial_ids=args.trials, output_dir=args.output_dir,
        ratings_file=args.ratings_file, ablations=args.ablations, likelihood_method=args.likelihood)
    print(client.stats, flush=True)


if __name__ == '__main__':
    main()
