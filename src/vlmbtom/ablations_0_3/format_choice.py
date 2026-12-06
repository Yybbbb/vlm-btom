"""Component 0's ablations: other ways to combine or choose the formats than the main model's equal mixing.

- value_score: the value score V(R) = log P(a | R) - lambda * C(R) of each format in a trial, P(a | R) the mean over
  the format's readings of sum_m P(m) P(a | m, z) at gamma = 1 and C(R) its number of entries, at every lambda in
  COST_WEIGHTS; the formats weighted by the renormalized exp(V(R)) (value_weighted_lambda_<lambda>) or the format with
  the highest V(R) (best_by_value_lambda_<lambda>). lambda = 0 weights the formats by the sum of prior x likelihood.
  No requests.
- rating_agreement: the format run_task's rating-agreement rule chose for each trial (run_task --ablations
  rating_agreement rates every reading while reading), that format's posterior alone. No requests here.

Component 6's saved records, the states and components 7-8 are the main model's (infer_mental_states.predict, gamma
= 1), so each row differs from the main model in how the formats are combined alone. A trial with no usable reading in
any format is predicted from the prior, as the main model is.
"""
import json

from vlmbtom.commands.infer_mental_states import RATING_AGREEMENT, REFERENCE_GAMMA, predict
from vlmbtom.inference import rating_scale, value_scores
from vlmbtom.readouts import forced_choice
from vlmbtom.results import load_representations, rating_agreement_file

COST_WEIGHTS = (0, 0.01, 0.03, 0.1, 0.3, 1)
VALUE_SELECTIONS = tuple(f"{kind}_lambda_{weight:g}" for weight in COST_WEIGHTS
                         for kind in ("value_weighted", "best_by_value"))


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


def _rows(main, failures, selections, values=None, rating_choices=None):
    """Return {selection: one answer dict (or None) per trial} at gamma = 1, on the participants' scale."""
    queries = main.data["queries"]
    questions = list(forced_choice.choices(queries, main.data.get("groups", [])))

    def convert(row, i, answers, gamma=None):
        result = rating_scale(answers, questions, queries)
        if answers is not None and result is None:
            failures.append(dict(kind="zero_distribution_mass", trial=main.ids[i], method=row))
        return result

    grids = predict(main.models, main.states, values, main.ids, {}, convert, list(selections), rating_choices,
                    gammas=(REFERENCE_GAMMA,), failures=failures)
    return {selection: grid[REFERENCE_GAMMA] for selection, grid in grids.items()}


def value_score(main, failures, client=None, indices=None):
    """Return the value rows ({row: one answer dict or None per trial}) and their outputs (each trial's value
    choices). No requests."""
    formats = load_representations(main.folder, format_candidates=list(main.models))
    costs = [{name: len(record['formats'][f'format_choice/{name}']['entries']) for name in main.models
              if f'format_choice/{name}' in record.get('formats', {})}
             for record in (formats.get(t, {}) for t in main.ids)]
    values = trial_values(main.models, costs, main.ids)
    return _rows(main, failures, VALUE_SELECTIONS, values=values), dict(value=values)


def rating_agreement(main, failures, client=None, indices=None):
    """Return the rating-agreement row and its outputs (each trial's chosen format), from the choices run_task saved
    in the main model's run folder. No requests."""
    choices = rating_agreement_choices(main.folder, main.task, main.ids)
    for t, chosen in zip(main.ids, choices, strict=True):
        if chosen is None:
            failures.append(dict(kind="no_rating_agreement_choice", trial=t, method=RATING_AGREEMENT,
                                 reason="no format had a valid rated reading"))
        elif chosen not in main.models:
            failures.append(dict(kind="rating_agreement_choice_not_inferred", trial=t, candidate=chosen,
                                 method=RATING_AGREEMENT, reason="the main model has no readings of the chosen format"))
    rows = _rows(main, failures, (RATING_AGREEMENT,), rating_choices=choices)
    return rows, dict(choices=[dict(id=t, chosen=c) for t, c in zip(main.ids, choices, strict=True)])
