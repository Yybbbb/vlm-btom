"""Infer mental states from the format readings and choices of a full reader run."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from vlmbtom.heldout import log_scoring, split_options
from vlmbtom.commands.run_task import TASKS
from vlmbtom.config import ROOT
from vlmbtom.evaluation.scoring import paired_statistics, participant_targets, reference_rows, score
from vlmbtom.readouts import bayesian, direct_thinking, forced_choice
from vlmbtom.representation.choice import development_fit
from vlmbtom.representation.format_choice.proposer import CANDIDATES
from vlmbtom.inference import mix_answers, rating_scale
from vlmbtom.results import choice_file, load_representations, run_folder, save, save_text, trial_folder
from vlmbtom.vlm.client import MissingCachedRequest, VLMClient, ordered_map

REFERENCE_GAMMA = 1
GAMMAS = (REFERENCE_GAMMA, 2, 4, 8, 16)
CANDIDATE_ORDER = ("everything", "predicates", "scene_graph", "positions", "grid")
LIKELIHOOD_NAME = "joint_thinking"


def weighted_readings(record, key):
    texts = record.get('readings', {}).get(key, [])
    weights = record.get('weights', {}).get(key)
    if weights is None:
        weights = [1 / len(texts) for _ in texts]
    if any(not np.isfinite(w) or w < 0 for w in weights):
        raise ValueError(f"Invalid saved reading weight for {key}")
    return [(text, None, weight) for text, weight in zip(texts, weights, strict=True)]


def fit_other_trials(predictions, observed, questions):
    fits = {g: [development_fit(row, truth, questions) if row else []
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


def prediction_grids(models, states, winners, equal_priors, label, ids, coverage, convert):
    """Apply one gamma to every reading on a trial before selecting or mixing formats."""
    selections = [*models, 'chosen_by_value', 'all_formats_mixed']
    grids = {name: {} for name in selections}
    for gamma in GAMMAS:
        by_form = {name: [bayesian.format_posteriors(m, states, gamma, equal_priors) for m in rows]
                   for name, rows in models.items()}
        if gamma == REFERENCE_GAMMA:
            coverage[label] = format_coverage(ids, by_form)
        for selection in selections:
            rows = []
            for i, winner in enumerate(winners):
                if selection == 'all_formats_mixed':
                    included = by_form.keys()
                else:
                    included = [winner if selection == 'chosen_by_value' else selection]
                posteriors = [by_form[n][i] for n in included if n in by_form and by_form[n][i] is not None]
                answers = bayesian.posterior_answers(posteriors, states)
                rows.append(convert(f'{selection}/{label}', i, answers, gamma))
            grids[selection][gamma] = rows
    return grids


def development_inputs(task, model):
    folder = run_folder(task, "reader", model) / "mental_states"
    return {p: json.loads((folder / f'{p}.json').read_text())
            for p in ('references', 'choices', 'ratings', 'states', 'likelihoods')
            if (folder / f'{p}.json').is_file()}


def development_gammas(saved, names, method, base, equal, label, questions, queries):
    """Reconstruct each development prediction grid in its saved trial order."""
    selections = [*names, 'chosen_by_value', 'all_formats_mixed']
    missing = [f'{key}.json' for key in ('ratings', 'references', 'likelihoods', 'states') if key not in saved]
    if missing:
        return {}, dict.fromkeys(selections, 'Missing development ' + ', '.join(missing))
    ids = saved['ratings']['ids']
    if method not in saved['states']:
        return {}, dict.fromkeys(selections, 'Development trials or state hypotheses are incomplete.')
    refs = saved['references']
    targets = {t: dict(zip(refs['tags'], [np.nan if v is None else v for v in row], strict=True))
               for t, row in zip(refs['ids'], refs['human'], strict=True)}
    observed = [targets.get(t, dict.fromkeys(refs['tags'], np.nan)) for t in ids]
    models = {n: saved['likelihoods'][f'format_choice/{n}/{base}'] for n in names
              if len(saved['likelihoods'].get(f'format_choice/{n}/{base}', [])) == len(ids)}
    choices = saved.get('choices', {})
    winners = [choices.get(str(t)) for t in ids]
    grids = prediction_grids(models, saved['states'][method], winners, equal, label, ids, {},
                             lambda _, i, answers, gamma: rating_scale(answers, questions, queries))
    fitted, reasons = {}, {}
    for selection in selections:
        required = (names if selection == 'all_formats_mixed' else
                    set(winners).intersection(names) if selection == 'chosen_by_value' else [selection])
        if selection == 'chosen_by_value' and any(str(t) not in choices for t in ids):
            reasons[selection] = 'Missing development choices.json or trial choice.'
        elif any(n not in models for n in required):
            reasons[selection] = 'Missing development likelihoods for the selected formats.'
        else:
            fits = {}
            for gamma, rows in grids[selection].items():
                values = [v for row, target in zip(rows, observed, strict=True) if row
                          for v in development_fit(row, target, questions)]
                if values:
                    fits[gamma] = mean(values)
            if fits:
                fitted[selection] = max(fits, key=fits.get)
            else:
                reasons[selection] = 'No finite development fit.'
    return fitted, reasons


def direct_inputs(folder, task, ids, ratings_file=None):
    """Load the per-trial format choices and the corresponding frame baseline."""
    path = choice_file(folder, 'format_choice')
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run run_task {task} with format_choice.")
    saved = json.loads(path.read_text())
    choice = saved['decisions']['format_choice']['by_value']
    choice_by_id = {item['id']: item['chosen'] for item in choice}
    winners = [choice_by_id[t] for t in ids]
    if ratings_file is None:
        ratings_file = folder / saved['ratings_file']
    if not (ROOT / ratings_file).is_file():
        raise FileNotFoundError(f"Missing {ratings_file}. Run run_task {task} with frame ratings.")
    existing = json.loads((ROOT / ratings_file).read_text())
    if 'frames/forced_choice' not in existing['ratings']:
        raise ValueError(f"Missing frames/forced_choice in {ratings_file}. Run run_task {task} with the frame baseline.")
    index = {trial: i for i, trial in enumerate(existing['ids'])}
    ratings = {'frames/forced_choice': [existing['ratings']['frames/forced_choice'][index[t]] for t in ids]}
    return winners, ratings


def run(task, candidates, methods, client, proposed_candidates=None, *,
        trial_ids=None, output_dir=None, ratings_file=None, heldout=False):
    split = split_options(task, heldout)
    if heldout and any(v is not None for v in (trial_ids, output_dir, ratings_file)):
        raise ValueError("Held-out inference requires the full split and its standard paths")
    config = TASKS[task]
    data = config.loader.load(task, **split)
    if trial_ids is not None:
        requested = set(map(str, trial_ids))
        trials = [trial for trial in data["trials"] if str(trial["id"]) in requested]
        missing = requested - {str(trial["id"]) for trial in trials}
        if missing or not trials:
            raise ValueError(f"Unknown development trial IDs: {sorted(missing)}")
        data = dict(data, trials=trials)
    queries = data['queries']
    prefix = forced_choice.header(data['instructions'], config.introduction)
    questions = list(forced_choice.choices(queries, data.get('groups', [])))
    ids = [trial['id'] for trial in data['trials']]
    folder = run_folder(task, 'reader', client.model_id, heldout=heldout)
    out = trial_folder(ROOT / output_dir if output_dir else folder / 'mental_states', trial_ids)
    scopes = {m: (proposed_candidates if m == 'proposed' and proposed_candidates else candidates) for m in methods}
    requested = {name for names in scopes.values() for name in names}
    try:
        representations = load_representations(task, 'reader', model=client.model_id, format_candidates=sorted(requested), heldout=heldout)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Run run_task to write missing saved readings for {client.model_id} under {folder}: {error.filename}") from None
    winners, ratings = direct_inputs(folder, task, ids, ratings_file)
    tags = [q['tag'] for q in queries]
    human = config.loader.human(task, **split)
    _, means = participant_targets(data, human)
    if not heldout:
        observed = [dict(zip(tags, row, strict=True)) for row in means]
    failures, coverage, sharpness, likelihoods, hypotheses = [], {}, {}, {}, {}
    omitted = {}
    state_client = VLMClient(client.settings, cache_only=True) if heldout else client
    for method in methods:
        try:
            hypotheses[method] = bayesian.prepare(state_client, prefix, queries, method)
        except MissingCachedRequest:
            if not heldout:
                raise
            omitted[f'bayesian_{method} (all rows)'] = 'Missing cached development state proposal.'
        except bayesian.InvalidStates as error:
            failures.append(dict(kind='invalid_states', method=method, reason=str(error)))

    headers = [forced_choice.header(t.get('instructions') or data['instructions'], config.introduction)
               for t in data['trials']]
    scales = [direct_thinking.question_scales(queries, t.get('displayed_query')) for t in data['trials']]
    names = sorted(requested, key=CANDIDATE_ORDER.index)
    scenes = {}
    direct = {}
    thinking = {}
    replies = {}
    for name in names:
        key = f'format_choice/{name}'
        scenes[name] = [weighted_readings(representations.get(t, {}), key) for t in ids]
        direct[name] = []
        for t, readings in zip(ids, scenes[name], strict=True):
            record = representations.get(t, {})
            for dropped in record.get('dropped', {}).get(key, []):
                failures.append(dict(kind='dropped_reading', trial=t, candidate=name, **dropped))
            saved = record.get('direct_ratings', {}).get(key, [])
            for j, rating in enumerate(saved):
                if rating is None:
                    failures.append(dict(kind='missing_direct_rating', trial=t, candidate=name, reading_index=j))
            direct[name].append(mix_answers(saved, [w for _, _, w in readings]))

        def answer(i):
            def answer_reading(scene):
                text, _, _ = scene
                return direct_thinking.rate(client, headers[i], text, scales[i])

            return ordered_map(client, answer_reading, scenes[name][i])

        replies[name] = ordered_map(client, answer, range(len(ids)))
        thinking[name] = []
        for i, results in enumerate(replies[name]):
            for j, (_, error) in enumerate(results):
                if error:
                    failures.append(dict(kind='unassessable_reading', trial=ids[i], candidate=name,
                                         method='direct_thinking', reading_index=j, reason=error))
            thinking[name].append(mix_answers([row for row, _ in results], [w for _, _, w in scenes[name][i]]))

    def convert(row, i, answers, gamma=None):
        result = rating_scale(answers, questions, queries)
        if answers is not None and result is None:
            failures.append(dict(kind='zero_distribution_mass', trial=ids[i], method=row, gamma=gamma))
        return result

    for label, estimates in [('forced_choice', direct), ('direct_thinking', thinking)]:
        coverage[label] = format_coverage(ids, estimates)
        mixed = []
        for i in range(len(ids)):
            row = mix_answers([values[i] for values in estimates.values()], [1] * len(estimates))
            mixed.append(convert(label, i, row) if label == 'direct_thinking' else row)
        ratings[f'format_choice/all_formats_mixed/{label}'] = mixed
    for name in names:
        ratings[f'format_choice/{name}/forced_choice'] = direct[name]
    ratings['format_choice/chosen_by_value/forced_choice'] = [
        direct[name][i] if name in direct else None for i, name in enumerate(winners)]

    if heldout:
        saved = development_inputs(task, client.model_id)
    for method in methods:
        if heldout and method not in hypotheses:
            omitted.setdefault(f'bayesian_{method} (all rows)', 'Invalid development state proposal.')
            continue
        states = hypotheses.get(method)
        base = f'bayesian_{method}_{LIKELIHOOD_NAME}'
        models = {}
        for name in scopes[method]:
            def infer(i):
                issues = []
                readings = scenes[name][i]
                if not states or not any(w > 0 for _, _, w in readings):
                    return None, issues
                return bayesian.rate(client, headers[i], states, issues, readings=readings), issues

            results = ordered_map(client, infer, range(len(ids)))
            models[name] = [model for model, _ in results]
            likelihoods[f'format_choice/{name}/{base}'] = models[name]
            for t, (_, issues) in zip(ids, results, strict=True):
                failures.extend(dict(issue, trial=t, candidate=name, method=method, likelihood_method=LIKELIHOOD_NAME)
                                for issue in issues)
        for equal in ([False, True] if method == 'proposed' else [False]):
            label = base + ('_equal_priors' if equal else '')
            grids = prediction_grids(models, states, winners, equal, label, ids, coverage, convert)
            if heldout:
                fitted, reasons = development_gammas(saved, scopes[method], method, base,
                                                      equal, label, questions, queries)
            for selection, predictions in grids.items():
                key = f'format_choice/{selection}/{label}'
                ratings[key] = predictions[REFERENCE_GAMMA]
                if heldout and selection not in fitted:
                    omitted[key + '_fitted_sharpness'] = reasons[selection]
                    continue
                selected = [fitted[selection]] * len(ids) if heldout else fit_other_trials(predictions, observed, questions)
                sharpness[key] = selected
                ratings[key + '_fitted_sharpness'] = [
                    predictions[g][i] if g else None for i, g in enumerate(selected)]

    for key, value in [('states', hypotheses), ('likelihoods', likelihoods), ('choices', dict(zip(ids, winners))),
                       ('direct_thinking', dict(ids=ids, readings=replies)), ('coverage', coverage),
                       ('sharpness', sharpness), ('ratings', dict(ids=ids, ratings=ratings))]:
        save(out / f'{key}.json', value)
    aligned = {k: [row or dict.fromkeys(tags) for row in rows] for k, rows in ratings.items()}
    scores = score(out, data, human, aligned, failures, [])
    write_summary(out, data, means, aligned, scores, heldout, omitted)
    save(out / 'diagnostics.json', failures)
    if heldout:
        log_scoring(client.model_id, task, "infer_mental_states", ids)


def write_summary(out, data, means, ratings, scores, heldout=False, omitted=None):
    """Count coverage on all trials, then compute Wu outcome strata offline."""
    tags = [q['tag'] for q in data['queries']]
    trials = data['trials']
    distributions = [g for g in data.get('groups', []) if g['kind'] == 'distribution']
    refs = reference_rows(dict(data, groups=distributions), [t['id'] for t in trials], [])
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
        cols = list(range(len(tags))) if scope == 'pooled' else [tags.index(scope)]
        target = means[:, cols]
        for name, rows in series.items():
            values = np.array([[row.get(tags[j]) for j in cols] for row in rows], dtype=float)
            available = np.isfinite(values)
            valid = available & np.isfinite(target)
            metrics = summary['metrics'].get(name, {})
            record = dict(scope=scope, series=name, n=len(trials) if heldout else int(valid.sum()), r=metrics.get('r', [None])[0],
                          mae=metrics.get('mae', [None])[0], missing=int((~available.any(axis=1)).sum()))
            for label, mask in strata.items():
                keep = valid & mask[:, None]
                r = paired_statistics(values[keep], target[keep])[0] if keep.sum() >= 2 else np.nan
                record[label] = float(r) if np.isfinite(r) else None
            records.append(record)
            table.append(['—' if v is None else f'{v:.4f}' if isinstance(v, float) else str(v)
                          for v in record.values()])
    save(out / 'summary.json', records)
    save_text(out / 'summary.md', ''.join('| ' + ' | '.join(row) + ' |\n' for row in table)
              + ''.join(f'\nOmitted {key} — {why}\n' for key, why in (omitted or {}).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=TASKS)
    parser.add_argument('--cache-only', action='store_true')
    parser.add_argument('--methods', nargs='+', choices=('poles', 'proposed'), default=['poles', 'proposed'])
    parser.add_argument('--candidates', nargs='+', choices=CANDIDATES, default=CANDIDATES)
    parser.add_argument('--proposed-candidates', nargs='+', choices=CANDIDATES)
    parser.add_argument('--trials', nargs='+', help='Restrict to named development trial IDs')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--ratings-file', type=Path, help='Frame baseline ratings from the matching direct-rating run')
    parser.add_argument("--heldout", action="store_true", help="Score only the held-out split")
    args = parser.parse_args()
    try:
        split_options(args.task, args.heldout)
    except ValueError as error:
        parser.error(str(error))
    if args.heldout and any(v is not None for v in (args.trials, args.output_dir, args.ratings_file)):
        parser.error("Held-out inference requires the full split and its standard paths")
    client = VLMClient(cache_only=args.cache_only)
    print(client.settings.banner(trial_folder(ROOT / args.output_dir if args.output_dir else run_folder(args.task, "reader", client.model_id, heldout=args.heldout) / "mental_states", args.trials)) + (" split=heldout" if args.heldout else ""), flush=True)
    run(args.task, args.candidates, args.methods, client, args.proposed_candidates,
        trial_ids=args.trials, output_dir=args.output_dir,
        ratings_file=args.ratings_file, heldout=args.heldout)
    print(client.stats, flush=True)


if __name__ == '__main__':
    main()
