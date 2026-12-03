"""Infer mental states with the proposal's model (components 4-8) from the format readings of a run_task run."""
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
from vlmbtom.readouts import (bayesian, forced_choice, free_text_predictive_check, key_steps, likelihood_designs,
                               picture_agreement, rule_check, structured_predictive_check, whole_reading_match)
from vlmbtom.readouts.inputs import stimulus, with_question
from vlmbtom.readouts.reweighting import (answer_counts, behaviour_weighting, check_weightings, match_weighting,
                                          mixture_weights, reweighted, rule_check_combinations)
from vlmbtom.representation.format_choice.proposer import CANDIDATES
from vlmbtom.representation.format_choice.situation import environment
from vlmbtom.inference import rating_scale, value_scores
from vlmbtom.results import load_representations, rating_agreement_file, run_folder, save, save_text, trial_folder
from vlmbtom.vlm.client import TransportFailure, VLMClient, ordered_map

# The model's likelihood sharpness. The fitted_gamma ablation gives each trial the gamma in GAMMAS that fits the other trials best.
REFERENCE_GAMMA = 1
GAMMAS = (REFERENCE_GAMMA, 2, 4, 8, 16)
CANDIDATE_ORDER = ("everything", "predicates", "scene_graph", "positions", "grid")
# Components 4-6 as proposed: states and priors per trial, likelihood from key-step log-probabilities.
PER_TRIAL = "per_trial"
PER_TRIAL_ROW = f"bayesian_{PER_TRIAL}_key_steps"
# Cost weights of the value score V(R) = log P(a | R) - lambda * C(R), all reported.
COST_WEIGHTS = (0, 0.01, 0.03, 0.1, 0.3, 1)
VALUE_SELECTIONS = tuple(f"{kind}_lambda_{weight:g}" for weight in COST_WEIGHTS
                         for kind in ("value_weighted", "best_by_value"))
# Ablations, off by default: alternatives to component 0's value score (with the row each adds), reading weights in
# place of the equal ones (each adds every row of the model, recomputed), fitted gamma, and other ways to read the
# likelihood of component 6c (each adds every row of the model with its own likelihood, also under each weighting).
FORMAT_CHOICE_ABLATIONS = {"equal_mixing": "all_formats_mixed", "rating_agreement": "chosen_by_rating_agreement"}
PREDICTIVE_CHECKS = (*structured_predictive_check.CHECKS, *free_text_predictive_check.CHECKS)
READING_WEIGHT_ABLATIONS = ("rule_check", "picture_agreement", "whole_reading_match", *PREDICTIVE_CHECKS,
                            "behaviour_explanation")
LIKELIHOOD_DESIGNS = likelihood_designs.DESIGNS
ABLATIONS = (*FORMAT_CHOICE_ABLATIONS, *READING_WEIGHT_ABLATIONS, "fitted_gamma", *LIKELIHOOD_DESIGNS)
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
    means best, by the mean of question_fits; None when no other trial has a prediction."""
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


def per_trial_models(client, data, module, headers, stimuli, queries, names, weights, representations, failures,
                     position):
    """Components 4-6 as proposed for every trial and format, asked at position (the task) with each trial.

    headers carry the instruction text without its pictures: these requests are parts of the model.
    Only the state request also shows the question picture, with the questions. weights holds, per format
    and trial, the weight of each valid reading. A reading is asked about, and named in the saved source,
    by its index in run_task (load_representations).

    Ask for the key steps of every reading, describe each trial's environment from its first reading
    with valid key steps (everything first), propose states and priors from that environment, then
    score every reading's key steps. Return per-trial state records and, per format, one model per
    trial (None when the trial has no states or the format no readings). Reasons are recorded.
    """
    agent, moves, noun = module.AGENT, module.MOVES, module.STIMULUS
    ids = [trial['id'] for trial in data['trials']]
    pictures = [len(trial['images']) for trial in data['trials']]
    jobs = [(name, i, j) for name in names for i in range(len(ids)) for j in range(len(weights[name][i]))]

    def ask(job):
        name, i, j = job
        key = f'format_choice/{name}'
        record = representations[ids[i]]
        return key_steps.request_steps(client, headers[i], record['readings'][key][j], record['formats'][key],
                                       agent, moves, pictures[i],
                                       dict(position, trial=ids[i], format=name,
                                            reading=record['reading_indices'][key][j]))

    replies = dict(zip(jobs, ordered_map(client, ask, jobs), strict=True))
    trials = []
    for i, t in enumerate(ids):
        source = next(((name, j) for name in CANDIDATE_ORDER if name in names
                       for j in range(len(weights[name][i])) if replies[name, i, j][1] is None), None)
        if source is None:
            failures.append(dict(kind='no_environment', trial=t, method=PER_TRIAL,
                                 reason='no reading with valid key steps'))
            trials.append(dict(id=t, environment=None, states=None))
            continue
        name, j = source
        key = f'format_choice/{name}'
        (_, revealing), _ = replies[name, i, j]
        text = environment(representations[t]['records'][key][j], representations[t]['formats'][key], noun, agent,
                           revealing, pictures[i])
        trials.append(dict(id=t, environment=text,
                           source=dict(format=name, reading=representations[t]['reading_indices'][key][j]),
                           revealing=revealing, states=None))

    def propose(i):
        if trials[i]['environment'] is None:
            return None, None
        try:
            text, shown = with_question(stimuli[i], trials[i]['environment'])
            return bayesian.prepare_in_situation(client, headers[i], queries, text, shown,
                                                 position=dict(position, trial=ids[i])), None
        except (bayesian.InvalidStates, TransportFailure) as error:
            return None, str(error)

    for trial, (states, error) in zip(trials, ordered_map(client, propose, range(len(ids))), strict=True):
        trial['states'] = states
        if error:
            failures.append(dict(kind='invalid_states', trial=trial['id'], method=PER_TRIAL, reason=error))

    def infer(job):
        name, i = job
        key = f'format_choice/{name}'
        readings = []
        for j, weight in enumerate(weights[name][i]):
            reply, error = replies[name, i, j]
            steps, revealing = reply if error is None else (None, None)
            readings.append(dict(reading_index=representations[ids[i]]['reading_indices'][key][j], weight=weight,
                                 error=error, steps=steps, revealing=revealing,
                                 record=representations[ids[i]]['records'][key][j],
                                 candidate=representations[ids[i]]['formats'][key]))
        issues = []
        group, = trials[i]['states']
        return key_steps.rate(client, headers[i], readings, group, agent, noun, pictures[i], issues,
                              dict(position, trial=ids[i], format=name)), issues

    jobs = [(name, i) for name in names for i in range(len(ids)) if trials[i]['states'] and weights[name][i]]
    models = {name: [None] * len(ids) for name in names}
    for (name, i), (model, issues) in zip(jobs, ordered_map(client, infer, jobs), strict=True):
        models[name][i] = model
        failures.extend(dict(issue, trial=ids[i], candidate=name, method=PER_TRIAL) for issue in issues)
    return trials, models


def likelihood_design_models(client, design, models, states, headers, module, ids, indices, failures, position):
    """Score every reading of the model's models again with the likelihood design (likelihood_designs.rate), asked
    at position (the task) with each trial and format.

    models holds, per format, the model's model of each trial (None without states or readings); its key steps,
    situations and states are reused, none is asked again. indices holds, per trial and format, each valid reading's
    index in run_task, in the order of the model's readings. Return the design's models in the same shape. Reasons
    are recorded.
    """
    kinds = module.MOVE_KINDS if design == 'likelihood_by_move_kind' else None
    jobs = [(name, i) for name, rows in models.items() for i, model in enumerate(rows) if model is not None]

    def infer(job):
        name, i = job
        issues = []
        group, = states[i]
        return likelihood_designs.rate(client, design, headers[i], models[name][i], indices[i][name], group,
                                       module.AGENT, kinds, issues, dict(position, trial=ids[i], format=name)), issues

    result = {name: [None] * len(ids) for name in models}
    for (name, i), (model, issues) in zip(jobs, ordered_map(client, infer, jobs), strict=True):
        result[name][i] = model
        failures.extend(dict(issue, trial=ids[i], candidate=name, method=PER_TRIAL) for issue in issues)
    return result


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


def per_trial_grids(models, states, values, ids, coverage, convert, ablations=(), rating_choices=None,
                    gammas=(REFERENCE_GAMMA,), weighting=None, design=None):
    """Predict every row at each of gammas: single formats, the value-score rows and the rows of the named ablations.

    The value weights use P(a | R) at gamma = 1 for every gamma. The equal_mixing ablation mixes the available
    formats with equal mass (all_formats_mixed); rating_agreement takes the format rating_choices names for each
    trial (chosen_by_rating_agreement). A trial without such a posterior has no prediction. weighting names the
    reading-weight ablation whose reweighted models these are; its rows and coverage are named <weighting>/<row>.
    design names the likelihood design whose models these are: <design>/<row>, or <design>/<weighting>/<row>.
    """
    prefix = ''.join(f'{name}/' for name in (design, weighting) if name)
    selections = [*models, *VALUE_SELECTIONS, *(FORMAT_CHOICE_ABLATIONS[name] for name in ablations
                                                 if name in FORMAT_CHOICE_ABLATIONS)]
    grids = {name: {} for name in selections}
    for gamma in gammas:
        by_form = {name: [bayesian.format_posteriors(model, states[i], gamma) if model else None
                          for i, model in enumerate(rows)] for name, rows in models.items()}
        if gamma == REFERENCE_GAMMA:
            coverage[prefix + PER_TRIAL_ROW] = format_coverage(ids, by_form)
        for selection in selections:
            rows = []
            for i in range(len(ids)):
                weights = None
                if selection == 'all_formats_mixed':
                    included = [n for n in by_form if by_form[n][i] is not None]
                elif selection == 'chosen_by_rating_agreement':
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
                answers = bayesian.posterior_answers([by_form[n][i] for n in included], states[i], weights)
                rows.append(convert(f'{prefix}{selection}/{PER_TRIAL_ROW}', i, answers, gamma))
            grids[selection][gamma] = rows
    return {prefix + selection: grid for selection, grid in grids.items()}


def trial_values(models, costs, ids):
    """Return each trial's value choices (value_choices) from the formats' models and entry counts."""
    return [dict(id=t, **value_choices({name: rows[i] for name, rows in models.items()}, costs[i]))
            for i, t in enumerate(ids)]


def weighted_grids(models, weightings, states, costs, ids, coverage, convert, gammas, design=None):
    """Predict every row of models again under each reading weighting (weighting -> log weights).

    Return the grids (per_trial_grids, named <weighting>/<row>, or <design>/<weighting>/<row> with design) and, per
    weighting, each reading's renormalized weight and the trials' value choices.
    """
    grids, weighted = {}, {}
    for weighting, log_weights in weightings.items():
        weighted_models = reweighted(models, log_weights)
        weighted_values = trial_values(weighted_models, costs, ids)
        grids.update(per_trial_grids(weighted_models, states, weighted_values, ids, coverage, convert,
                                     gammas=gammas, weighting=weighting, design=design))
        weighted[weighting] = dict(weights=mixture_weights(weighted_models, log_weights), value=weighted_values)
    return grids, weighted


def baseline_ratings(folder, task, ids, ratings_file=None):
    """Return the VLM-alone row (frames/forced_choice) for ids from run_task's ratings.json in folder, or ratings_file."""
    path = ROOT / ratings_file if ratings_file else folder / 'ratings.json'
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run run_task {task} with frame ratings.")
    existing = json.loads(path.read_text())
    if 'frames/forced_choice' not in existing['ratings']:
        raise ValueError(f"Missing frames/forced_choice in {path}. Run run_task {task} with the frame baseline.")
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


def run(task, candidates, client, *, trial_ids=None, output_dir=None, ratings_file=None, ablations=()):
    """Infer mental states with the proposal's model on every trial of task (or trial_ids) from the readings of the
    given formats.

    ablations names the ablations to add (ABLATIONS): the rows of an alternative to component 0's value score
    (rating_agreement reads the per-trial choices run_task saved); every row of the model recomputed with other
    reading weights (rule_check asks for each trial's rules and each reading's answers, picture_agreement asks each
    reading's claims against the pictures, whole_reading_match asks whether each reading matches the pictures, the
    structured predictive checks ask each reading's predicted values per step or rolled forward and whether the
    pictures show them, the free-text predictive checks ask for a description of each later picture and whether the
    picture matches it, behaviour_explanation needs no request; with rule_check and a component 3 check both on,
    every row also with the product of their weights, no request); with fitted_gamma, for every row, gamma fitted
    leave-one-trial-out over GAMMAS; or every row of the model, also under each weighting, with the likelihood read
    another way (LIKELIHOOD_DESIGNS: by elimination, by move kind, by yes or no), from the model's key steps,
    situations and states. With trial_ids, read the readings that run_task wrote for the same trial selection. The
    predictive checks are refused for a task with a trial of one picture, likelihood_by_move_kind for a task without
    move kinds. Once the ablations, trial IDs, saved readings and ratings files are checked, print the client's run
    name and save it with the outputs (start_run).
    """
    unknown = set(ablations) - set(ABLATIONS)
    if unknown:
        raise ValueError(f"Unknown ablations {sorted(unknown)}")
    config = TASKS[task]
    if not hasattr(config.representation, "MOVES"):
        raise ValueError(f"{task} defines no agent moves for the key-step likelihood")
    if 'likelihood_by_move_kind' in ablations:
        if not hasattr(config.representation, "MOVE_KINDS"):
            raise ValueError(f"The two-stage likelihood (likelihood_by_move_kind) does not apply to {task}: it defines "
                             f"no move kinds, and each step offers its {len(config.representation.MOVES)} moves")
        likelihood_designs.check_kinds(config.representation.MOVE_KINDS, config.representation.MOVES)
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
    # These requests are parts of the model: the instruction text without its pictures.
    prefix = instruction_header(data, config.introduction, with_pictures=False)
    questions = list(forced_choice.choices(queries, data.get('groups', [])))
    ids = [trial['id'] for trial in data['trials']]
    folder = run_folder(task, client.model_id)
    source = trial_folder(folder, trial_ids)
    out = trial_folder(ROOT / output_dir if output_dir else folder / 'mental_states', trial_ids)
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
    failures, coverage, sharpness, likelihoods = [], {}, {}, {}
    headers = [forced_choice.header(t['instructions'], config.introduction) if t.get('instructions') else prefix
               for t in data['trials']]
    stimuli = [stimulus(t, config.representation) for t in data['trials']]
    pictures = [len(t['images']) for t in data['trials']]
    weights = {}
    for name in names:
        key = f'format_choice/{name}'
        weights[name] = [reading_weights(representations.get(t, {}), key) for t in ids]
        for t in ids:
            for dropped in representations.get(t, {}).get('dropped', {}).get(key, []):
                failures.append(dict(kind='dropped_reading', trial=t, candidate=name, **dropped))

    def convert(row, i, answers, gamma=None):
        result = rating_scale(answers, questions, queries)
        if answers is not None and result is None:
            failures.append(dict(kind='zero_distribution_mass', trial=ids[i], method=row, gamma=gamma))
        return result

    trials, models = per_trial_models(client, data, config.representation, headers, stimuli, queries, names,
                                      weights, representations, failures, dict(task=task))
    states = [trial['states'] for trial in trials]
    for name, rows in models.items():
        likelihoods[f'format_choice/{name}/{PER_TRIAL_ROW}'] = rows
    costs = [{name: len(representations[t]['formats'][f'format_choice/{name}']['entries'])
              for name in models if f'format_choice/{name}' in representations.get(t, {}).get('formats', {})}
             for t in ids]
    values = trial_values(models, costs, ids)
    if rating_choices is not None:
        for t, chosen in zip(ids, rating_choices, strict=True):
            if chosen is None:
                failures.append(dict(kind='no_rating_agreement_choice', trial=t,
                                     reason='no format had a valid rated reading'))
            elif chosen not in models:
                failures.append(dict(kind='rating_agreement_choice_not_inferred', trial=t, candidate=chosen,
                                     reason='the chosen format is not among --candidates'))
    weightings, checks = {}, {}
    environments = [trial['environment'] for trial in trials]
    readings = [{name: representations.get(t, {}).get('readings', {}).get(f'format_choice/{name}', [])
                 for name in names} for t in ids]
    records = [{name: representations.get(t, {}).get('records', {}).get(f'format_choice/{name}', [])
                for name in names} for t in ids]
    # Each valid reading's index in run_task (0 to k - 1, counting dropped readings): its positions' reading.
    indices = [{name: representations.get(t, {}).get('reading_indices', {}).get(f'format_choice/{name}', [])
                for name in names} for t in ids]
    formats = [{name: representations.get(t, {}).get('formats', {}).get(f'format_choice/{name}')
                for name in names} for t in ids]
    if 'rule_check' in ablations:
        checks['rule_check'] = rule_check.check_trials(client, ids, headers, environments, readings, indices,
                                                       pictures, failures, dict(task=task))
        weightings.update(check_weightings('rule_check', answer_counts(checks['rule_check'], names)))
    if 'picture_agreement' in ablations:
        checks['picture_agreement'] = picture_agreement.check_trials(client, ids, headers, stimuli, environments,
                                                                     records, indices, formats, failures,
                                                                     dict(task=task))
        weightings.update(check_weightings('picture_agreement', answer_counts(checks['picture_agreement'], names)))
    if 'whole_reading_match' in ablations:
        checks['whole_reading_match'] = whole_reading_match.check_trials(client, ids, headers, stimuli, environments,
                                                                         readings, indices, failures, dict(task=task))
        weightings['whole_reading_match'] = match_weighting(checks['whole_reading_match'], names)
    for check in structured_predictive_check.CHECKS:
        if check in ablations:
            checks[check] = structured_predictive_check.check_trials(
                client, check, ids, headers, stimuli, environments, records, indices, formats,
                config.representation.STIMULUS, failures, dict(task=task))
            weightings.update(check_weightings(check, answer_counts(checks[check], names)))
    for check in free_text_predictive_check.CHECKS:
        if check in ablations:
            checks[check] = free_text_predictive_check.check_trials(
                client, check, ids, headers, stimuli, environments, records, indices, formats,
                config.representation.STIMULUS, failures, dict(task=task))
            weightings.update(check_weightings(check, answer_counts(checks[check], names)))
    if 'behaviour_explanation' in ablations:
        weightings['behaviour_explanation'] = behaviour_weighting(models)
    if 'rule_check' in ablations:
        for check in COMPONENT_3_CHECKS:
            if check in ablations:
                weightings.update(rule_check_combinations(weightings, check))
    fitted = 'fitted_gamma' in ablations
    gammas = GAMMAS if fitted else (REFERENCE_GAMMA,)
    grids = per_trial_grids(models, states, values, ids, coverage, convert, ablations, rating_choices, gammas)
    reweighted_rows, weighted = weighted_grids(models, weightings, states, costs, ids, coverage, convert, gammas)
    grids.update(reweighted_rows)
    designs = {}
    for design in LIKELIHOOD_DESIGNS:
        if design not in ablations:
            continue
        design_models = likelihood_design_models(client, design, models, states, headers, config.representation, ids,
                                                 indices, failures, dict(task=task))
        for name, rows in design_models.items():
            likelihoods[f'format_choice/{design}/{name}/{PER_TRIAL_ROW}'] = rows
        design_values = trial_values(design_models, costs, ids)
        grids.update(per_trial_grids(design_models, states, design_values, ids, coverage, convert, gammas=gammas,
                                     design=design))
        # Behaviour weighting weights a reading by its P(a | z), here under the design's likelihood.
        design_weightings = {weighting: behaviour_weighting(design_models) if weighting == 'behaviour_explanation'
                             else log_weights for weighting, log_weights in weightings.items()}
        design_rows, design_weighted = weighted_grids(design_models, design_weightings, states, costs, ids, coverage,
                                                      convert, gammas, design=design)
        grids.update(design_rows)
        designs[design] = dict(value=design_values)
        if design_weighted:
            designs[design]['reading_weights'] = design_weighted
    for selection, predictions in grids.items():
        key = f'format_choice/{selection}/{PER_TRIAL_ROW}'
        ratings[key] = predictions[REFERENCE_GAMMA]
        if fitted:
            selected = fit_other_trials(predictions, observed, questions)
            sharpness[key] = selected
            ratings[key + '_fitted_sharpness'] = [predictions[g][i] if g else None for i, g in enumerate(selected)]

    outputs = [('states', trials), ('likelihoods', likelihoods), ('value', values), ('coverage', coverage),
               ('ratings', dict(ids=ids, ratings=ratings))]
    if fitted:
        outputs.append(('sharpness', sharpness))
    outputs.extend(checks.items())
    if weighted:
        outputs.append(('reading_weights', weighted))
    outputs.extend(designs.items())
    for key, value in outputs:
        save(out / f'{key}.json', value)
    aligned = {k: [row or dict.fromkeys(tags) for row in rows] for k, rows in ratings.items()}
    scores = score(out, data, human, aligned, failures, [])
    write_summary(out, data, means, aligned, scores)
    # The failure records, and the client's requests that failed every transport attempt, counted by reason.
    save(out / 'diagnostics.json',
         dict(failures=failures, requests=dict(transport_failures=client.stats.transport_failures)))


def write_summary(out, data, means, ratings, scores):
    """Count coverage on all trials, then compute Wu outcome strata offline. summary.md shows the constant row as
    Random, the proposal's floor."""
    tags = [q['tag'] for q in data['queries']]
    trials = data['trials']
    distributions = [g for g in data.get('groups', []) if g['kind'] == 'distribution']
    refs = reference_rows(dict(data, groups=distributions), [t['id'] for t in trials])
    series = dict(ratings)
    series.update({name: [dict(zip(tags, row, strict=True)) for row in rows] for name, rows in refs.items()})
    strata = {}
    if data['task'] in ('wu1', 'wu2'):
        success = np.array([t['truth']['frames'][-1]['red'] == t['truth']['goal'] for t in trials])
        strata = {'fail r': ~success, 'success r': success}
    fields = ['Scope', 'Series', 'n', 'r', 'MAE', 'Trials without prediction', *strata]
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
                          mae=metrics.get('mae', [None])[0], missing=int((~available.any(axis=1)).sum()))
            for label, mask in strata.items():
                keep = valid & mask[:, None]
                r = paired_statistics(values[keep], target[keep])[0] if keep.sum() >= 2 else np.nan
                record[label] = float(r) if np.isfinite(r) else None
            records.append(record)
            shown = dict(record, series=CONSTANT_LABEL) if name == 'constant' else record
            table.append(['—' if v is None else f'{v:.4f}' if isinstance(v, float) else str(v)
                          for v in shown.values()])
    save(out / 'summary.json', records)
    save_text(out / 'summary.md', ''.join('| ' + ' | '.join(row) + ' |\n' for row in table))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    add_run_option(parser)
    parser.add_argument('--candidates', nargs='+', choices=CANDIDATES, default=CANDIDATES)
    parser.add_argument('--ablations', nargs='+', choices=ABLATIONS, default=(),
                        help='Add the rows of these ablations (off by default)')
    parser.add_argument('--trials', nargs='+', help='Restrict to named trial IDs, reading the run_task subset for them')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--ratings-file', type=Path, help='Frame baseline ratings (default: the run_task ratings.json)')
    args = parser.parse_args()
    if not hasattr(TASKS[args.task].representation, "MOVES"):
        parser.error(f"{args.task} defines no agent moves for the key-step likelihood")
    client = VLMClient(run=args.run)
    run(args.task, args.candidates, client, trial_ids=args.trials, output_dir=args.output_dir,
        ratings_file=args.ratings_file, ablations=args.ablations)
    print(client.stats, flush=True)


if __name__ == '__main__':
    main()
