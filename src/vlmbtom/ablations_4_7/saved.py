"""The main model's saved inference, read-only: the task, its states, component 6's records and the saved rows.

Components 7-8 are recomputed from the saved records with the main model's own code (infer_mental_states.predict:
all_formats_mixed, gamma = 1). Loading checks that this reproduces the saved main-model row, so that every ablation row
computed the same way differs from the main model only in what the ablation replaces.
"""
import json
from math import isclose
from pathlib import Path
from typing import NamedTuple

from vlmbtom.commands.infer_mental_states import (CANDIDATE_ORDER, MAIN_LIKELIHOOD, MAIN_ROW, MIXED, REFERENCE_GAMMA,
                                                  ROW, output_name, predict)
from vlmbtom.commands.run_task import TASKS, instruction_header
from vlmbtom.inference import rating_scale
from vlmbtom.readouts import forced_choice
from vlmbtom.readouts.likelihood import state_order
from vlmbtom.results import load_representations, run_folder

# Largest difference allowed between a recomputed and a saved answer (both are sums of floats in the same order).
TOLERANCE = 1e-9


class MainModel(NamedTuple):
    """The main model of one task and setting, as saved."""

    task: str
    folder: Path        # outputs/models/<model>[-thinking]/<task>
    data: dict          # the task's trials and questions
    human: dict         # participant responses
    task_states: dict   # components 4-5 and the state scores (states.json)
    models: dict        # format -> one component 6 model list per trial (None where the format has no reading)
    rows: list          # the saved main-model row: one answer dict (or None) per trial

    @property
    def ids(self):
        return [trial["id"] for trial in self.data["trials"]]

    @property
    def states(self):
        return self.task_states["states"]

    @property
    def tags(self):
        return [query["tag"] for query in self.data["queries"]]


def load(task, folder=None):
    """Load the main model of task from folder (default: run_folder(task), which follows VLM_THINKING) and check that
    recomputing components 7-8 reproduces its saved row; raise ValueError otherwise."""
    folder = folder or run_folder(task)
    source = folder / output_name(MAIN_LIKELIHOOD)
    if not (source / "ratings.json").is_file():
        raise FileNotFoundError(f"No main model in {source}: run infer_mental_states {task} first.")
    config = TASKS[task]
    data = config.loader.load(task)
    saved = json.loads((source / "ratings.json").read_text())
    ids = [trial["id"] for trial in data["trials"]]
    if saved["ids"] != ids or saved["main"] != MAIN_ROW or saved["likelihood"] != MAIN_LIKELIHOOD:
        raise ValueError(f"{source / 'ratings.json'} is not the main model over every trial of {task}")
    likelihoods = json.loads((source / "likelihoods.json").read_text())
    prefix, suffix = "format_choice/", f"/{ROW}"
    models = {key[len(prefix):-len(suffix)]: rows for key, rows in likelihoods.items()}
    main = MainModel(task, folder, data, config.loader.human(task), json.loads((source / "states.json").read_text()),
                     models, saved["ratings"][MAIN_ROW])
    recomputed = bayesian_rows(main, main.models, main.states, [])
    mismatch = [t for t, new, old in zip(ids, recomputed, main.rows, strict=True) if not same_row(new, old)]
    if mismatch:
        raise ValueError(f"Recomputing components 7-8 does not reproduce the saved main model of {task} on trials "
                         f"{mismatch[:5]}{' ...' if len(mismatch) > 5 else ''}")
    return main


class Readings(NamedTuple):
    """The inputs of the main model's component 6 requests, read-only."""

    agent: str
    headers: list   # the prompt header of each trial (the instruction text without its pictures)
    texts: dict     # format -> per trial, the reading texts in the order of the main model's records
    indices: dict   # format -> per trial, each reading's index in run_task (counting dropped readings), its positions'


def readings(main):
    """Return the headers and reading texts the main model's component 6 judged (run_task's saved readings).

    Raise ValueError unless every format and trial has as many readings as the main model's records, each listing
    the states in the order the main model's request for that reading listed them (so the texts are the same)."""
    config = TASKS[main.task]
    names = sorted(main.models, key=CANDIDATE_ORDER.index)
    representations = load_representations(main.folder, format_candidates=names)
    prefix = instruction_header(main.data, config.introduction, with_pictures=False)
    headers = [forced_choice.header(t["instructions"], config.introduction) if t.get("instructions") else prefix
               for t in main.data["trials"]]
    texts = {name: [representations.get(t, {}).get("readings", {}).get(f"format_choice/{name}", []) for t in main.ids]
             for name in names}
    indices = {name: [representations.get(t, {}).get("reading_indices", {}).get(f"format_choice/{name}", [])
                      for t in main.ids] for name in names}
    ids = [f"S{k}" for k in range(1, len(main.states) + 1)]
    for name in names:
        for i, trial in enumerate(main.ids):
            model = main.models[name][i]
            records = model[0]["readings"] if model else []
            if len(records) != len(texts[name][i]) or any(
                    record["order"] != [ids[k] for k in state_order(text, len(ids))]
                    for record, text in zip(records, texts[name][i])):
                raise ValueError(f"The saved readings of {main.task} trial {trial} ({name}) are not those the main "
                                 "model judged")
    return Readings(config.representation.AGENT, headers, texts, indices)


def same_row(new, old):
    if new is None or old is None:
        return new is old
    return new.keys() == old.keys() and all(
        (new[k] is None and old[k] is None) or
        (new[k] is not None and old[k] is not None and isclose(new[k], old[k], rel_tol=0, abs_tol=TOLERANCE))
        for k in new)


def bayesian_rows(main, models, states, failures, name="row"):
    """Return components 7-8 of the main model (all_formats_mixed, gamma = 1) from component 6's models and the
    states (with their priors and scores): one answer dict (or None) per trial, on the participants' scale.

    A trial with no usable reading in any format is predicted from the prior (logged in failures as prior_fallback).
    """
    queries = main.data["queries"]
    questions = list(forced_choice.choices(queries, main.data.get("groups", [])))

    def convert(row, i, answers, gamma=None):
        result = rating_scale(answers, questions, queries)
        if answers is not None and result is None:
            failures.append(dict(kind="zero_distribution_mass", trial=main.ids[i], method=name))
        return result

    fallbacks = []
    grids = predict(models, states, None, main.ids, {}, convert, [MIXED], gammas=(REFERENCE_GAMMA,),
                    failures=fallbacks)
    failures.extend(dict(failure, method=name) for failure in fallbacks)
    return grids[MIXED][REFERENCE_GAMMA]
