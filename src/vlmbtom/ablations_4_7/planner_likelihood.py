"""Component 6's ablation, the one that starts from the original papers' model: the planner's likelihood replaced by
the VLM's joint written likelihood, everything else the original model's.

Both rows read the scene's truth, use the original papers' states (original_states.ORIGINAL, coarsened where the
paper's are too many) with their prior (uniform) and their answer mapping, and components 7-8 of the main model's code:
- original_model: the original model on those states.
  - Wu et al. (2023): there is nothing to coarsen (help or hinder, prior 0.5 each, rating = P(help) x 100), so the
    row is the published predictions (model/experiments/experiment<n>/models.csv in counterfactual_agents), which give
    the paper's r (0.97, 0.72) exactly; running the code again gives different numbers (up to 40 points).
  - Baker et al. (2017), experiment 1 (baker1): the authors' BToM planner (MATLAB, run in Octave by
    btom_coarse_likelihood.m) gives log P(path | rewards, initial belief) for the 48 coarsened states, at the
    authors' best-fitting beta (2.5); the posterior is taken with components 7-8. A third row,
    original_model_full, is the published predictions of the full model (7 reward levels per truck, the whole
    belief grid) at the same beta, for reference: it differs from original_model in the coarsening alone.
- original_model_vlm_likelihood: the VLM's joint written likelihood (the main model's component 6 prompt) on the truth
  reading (representation/truth_reading.py), SAMPLES times per trial (sample s, the states listed in an order shuffled
  with s and the request sent with seed s; asked at the stage "joint_likelihood" with the task, ablation, trial, sample
  and attempt), each sample's posterior mixed with equal weight, as the main model mixes its 15 readings.
"""
import csv
import json
import os
import random
import shlex
import subprocess
from pathlib import Path

import numpy as np

from vlmbtom.commands.run_task import TASKS
from vlmbtom.config import OUTPUT_ROOT, SOURCE_ROOT, require_source
from vlmbtom.readouts import forced_choice
from vlmbtom.readouts.likelihood import (JOINT, JOINT_ATTEMPTS, JOINT_CORRECTION, JOINT_OUTPUT_TOKENS, check_joint,
                                         joint_checks, mixed, reading_record)
from vlmbtom.readouts.mental_states import enumerate_states
from vlmbtom.representation import truth_reading
from vlmbtom.representation.format_choice.proposer import answer_words, question_labels
from vlmbtom.tasks.baker import CUISINES
from vlmbtom.vlm.client import TransportFailure, join, ordered_map

from .original_states import ORIGINAL, header
from .saved import bayesian_rows

ORIGINAL_ROW = "original_model"
PUBLISHED_ROW = "original_model_full"
ROW = "original_model_vlm_likelihood"
SAMPLES = 15
# Wu et al.'s experiments with the original model's published predictions.
EXPERIMENTS = {"wu1": 1, "wu2": 2}
BAKER = "baker1"
# The tasks with an original model: Wu's two experiments and Baker's experiment 1.
TASKS_WITH_ORIGINAL = (*EXPERIMENTS, BAKER)
WU_SCORES = {"the blue player is trying to help the red player reach the star": 100,
             "the blue player is trying to hinder the red player from reaching the star": 0}

# Baker et al. (2017), experiment 1: the BToM code, the beta its authors' analysis picks (correlation_analysis.m: the
# best summed correlation over beta = 0.5:0.5:10), the reward level (1-7) of each coarsened level ("a little", "a
# lot": levels 2 and 6, the middles of the lower and upper halves of the 7-level grid) and each initial belief of
# original_states.ORIGINAL (over Lebanese, Mexican, nothing in the spot marked "?"; vertices and edge midpoints of the
# authors' belief grid, which has steps of 1/6).
BTOM = "BToM/BeliefDesireInference"
BTOM_BETA = 2.5
BTOM_REWARD_LEVELS = (2, 6)
BTOM_BELIEFS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (.5, 0, .5), (0, .5, .5))
BTOM_LIKELIHOODS = OUTPUT_ROOT / "ablations_4_7" / "btom_coarse_likelihood.json"
# The command running Octave (10.3, conda-forge; the environment must be activated, hence conda run).
OCTAVE = os.environ.get("BTOM_OCTAVE", "conda run -n btom-octave octave-cli")


def btom_likelihoods():
    """Return the BToM planner's log likelihoods of the coarsened states (btom_coarse_likelihood.m), computing them
    with Octave the first time."""
    source = require_source(SOURCE_ROOT / BTOM, "Baker et al. BToM code")
    if not BTOM_LIKELIHOODS.is_file():
        BTOM_LIKELIHOODS.parent.mkdir(parents=True, exist_ok=True)
        points = "; ".join(" ".join(str(b[w]) for b in BTOM_BELIEFS) for w in range(3))
        call = (f"addpath('{Path(__file__).parent}'); btom_coarse_likelihood('{source}', '{BTOM_LIKELIHOODS}', "
                f"{BTOM_BETA}, [{' '.join(map(str, BTOM_REWARD_LEVELS))}], [{points}]);")
        subprocess.run([*shlex.split(OCTAVE), "--no-gui", "--no-init-file", "--eval", call], check=True)
    data = json.loads(BTOM_LIKELIHOODS.read_text())
    if (data["beta"] != BTOM_BETA or tuple(data["reward_levels"]) != BTOM_REWARD_LEVELS
            or not np.allclose(data["belief_points"], BTOM_BELIEFS)):
        raise ValueError(f"{BTOM_LIKELIHOODS} was computed with other settings; delete it to compute it again")
    return data


def _baker_index(state):
    """Return the reward levels (Korean, Lebanese, Mexican) and the initial belief's index of a coarsened state."""
    variables = {v["name"]: v["levels"] for v in ORIGINAL[BAKER]}
    rewards = tuple(BTOM_REWARD_LEVELS[variables[f"{c.lower()}_reward"].index(state["levels"][f"{c.lower()}_reward"])]
                    for c in CUISINES)
    return rewards, variables["initial_belief"].index(state["levels"]["initial_belief"])


def original_states(task):
    """Return the original model's states of task: the original papers' levels, the uniform prior and the papers'
    answer mapping (Baker: each truck's reward level, and the initial belief as the authors smooth it, written on
    the 1-7 rating scale, min + 6 x probability, so that the ratings normalized give the probabilities)."""
    states = enumerate_states(ORIGINAL[task])
    beliefs = btom_likelihoods()["beliefs"] if task == BAKER else None
    for state in states:
        state["prior"] = 1 / len(states)
        if task in EXPERIMENTS:
            state["answers"] = {"intention": WU_SCORES[state["levels"]["intention"]]}
            continue
        rewards, belief = _baker_index(state)
        state["answers"] = {f"desire_{c.lower()}": level for c, level in zip(CUISINES, rewards, strict=True)}
        state["answers"].update({f"belief_{w}": 1 + 6 * p for w, p in zip(("lebanese", "mexican", "none"),
                                                                           beliefs[belief], strict=True)})
    return states


def _scenario(trial_id):
    """Return the number of the BToM scenario of a baker1 trial id (scenario-NN)."""
    return int(trial_id.rsplit("-", 1)[1])


def btom_planner(main, states, failures):
    """Return the original model's row for baker1 (the planner's likelihood of each trial's path for every coarsened
    state, components 7-8) and its records."""
    data = btom_likelihoods()
    rewards = [tuple(r) for r in data["rewards"]]
    index = [(rewards.index(r), b) for r, b in map(_baker_index, states)]
    by_scenario = {s["scenario"]: np.array(s["log_likelihood"]) for s in data["scenarios"]}
    priors = [state["prior"] for state in states]
    records = []
    for trial_id in main.ids:
        table = by_scenario[_scenario(trial_id)]
        logs = np.array([table[k, b] for k, b in index])
        records.append(reading_record(1, np.exp(logs - logs.max()).tolist(), priors, scenario=_scenario(trial_id),
                                      log_likelihood=logs.tolist()))
    models = {"planner": [mixed([record]) for record in records]}
    return bayesian_rows(main, models, states, failures, ORIGINAL_ROW), records


def published_btom(ids):
    """Return the published predictions of Baker et al.'s full BToM model at BTOM_BETA for the baker1 trials."""
    from scipy.io import loadmat
    path = require_source(SOURCE_ROOT / BTOM / "data/btom_results_complete.mat", "Baker et al. BToM predictions")
    data = loadmat(path)
    b = [float(v) for v in data["beta_score_values"].ravel()].index(BTOM_BETA)
    rows = []
    for trial_id in ids:
        n = _scenario(trial_id) - 1
        desire, belief = data["desire_model"][:, n, b], data["belief_model"][:, n, b]
        rows.append({**{f"desire_{c.lower()}": float(v) for c, v in zip(CUISINES, desire, strict=True)},
                     **{f"belief_{w}": float(v) for w, v in zip(("lebanese", "mexican", "none"), belief,
                                                                strict=True)}})
    return rows


def published(task, ids):
    """Return the original model's published rating of each trial (Wu: numerical_intention = P(help) x 100)."""
    path = require_source(SOURCE_ROOT / f"counterfactual_agents/model/experiments/experiment{EXPERIMENTS[task]}/"
                                        "models.csv", "Wu et al. model predictions")
    with path.open() as stream:
        values = {int(row["trial"]): float(row["numerical_intention"]) for row in csv.DictReader(stream)}
    return [{"intention": values[int(trial)]} for trial in ids]


def seeded_reading(client, header_, text, states, agent, sample, weight, position):
    """The main model's joint written likelihood for one text, as sample number sample: the states listed in an order
    shuffled with sample as the random seed, the request sent with seed sample and asked at position (which names the
    trial) with sample and the attempt. Return its record (likelihood.reading_record) and issues."""
    ids = [f"S{i}" for i in range(1, len(states) + 1)]
    order = list(range(len(states)))
    random.Random(sample).shuffle(order)
    listing = "\n".join(f"{ids[k]}: {states[k]['state']}" for k in order)
    prompt = join(header_, text + JOINT.format(agent=agent, states=listing))
    priors = [state["prior"] for state in states]
    request, faults, value, issues = prompt, [], None, []
    details = dict(sample=sample, order=[ids[k] for k in order], faults=faults)
    for attempt in range(1, JOINT_ATTEMPTS + 1):
        try:
            value = check_joint(client.json(request, position=dict(position, stage="joint_likelihood", sample=sample,
                                                                   attempt=attempt),
                                            seed=sample, max_tokens=JOINT_OUTPUT_TOKENS), ids)
            break
        except TransportFailure as error:
            issues.append(dict(kind="transport_failure", reason=str(error)))
            return reading_record(weight, None, priors, error=f"transport failure: {error}", **details), issues
        except (KeyError, TypeError, ValueError) as error:
            faults.append(str(error))
            request = join(prompt, JOINT_CORRECTION.format(attempt=attempt, error=error))
    if value is None:
        issues.append(dict(kind="invalid_joint_likelihood", reason=faults[-1]))
        return reading_record(weight, None, priors, error=faults[-1], **details), issues
    details.update(shows_behaviour=value["shows_behaviour"], behaviour=value["behaviour"],
                   alternatives=value["alternatives"], percents=value["percents"])
    if not value["shows_behaviour"]:
        issues.append(dict(kind="no_behaviour_in_reading", reason="the truth reading does not show the behaviour"))
        return reading_record(weight, None, priors, error="the reading does not show the behaviour", **details), issues
    return reading_record(weight, [p / 100 for p in value["percents"]], priors, error=None, **details), issues


def planner_likelihood(main, failures, client, indices=None):
    """Return the original model's row and the row with the VLM's likelihood ({row: one answer dict per trial}, or
    None for a pilot over indices) and the outputs (the truth readings, component 6's records and checks)."""
    task = main.task
    if task not in TASKS_WITH_ORIGINAL:
        raise ValueError(f"No original model for {task}")
    states = original_states(task)
    agent = TASKS[task].representation.AGENT

    def restricted(trial):
        queries = trial.get("queries", main.data["queries"])
        questions = list(forced_choice.choices(queries, trial.get("groups", main.data.get("groups", []))))
        return answer_words(question_labels(trial, queries, questions))

    texts = [truth_reading.reading(task, trial, restricted(trial)) for trial in main.data["trials"]]
    chosen = range(len(main.ids)) if indices is None else indices
    first = header(main)
    headers = [first for _ in main.ids]
    jobs = [(i, sample) for i in chosen for sample in range(SAMPLES)]

    def ask(job):
        i, sample = job
        return seeded_reading(client, headers[i], texts[i], states, agent, sample, 1 / SAMPLES,
                              dict(task=task, ablation=ROW, trial=main.ids[i]))

    records = [[] for _ in main.ids]
    for (i, sample), (record, issues) in zip(jobs, ordered_map(client, ask, jobs), strict=True):
        records[i].append(record)
        failures.extend(dict(issue, trial=main.ids[i], sample=sample, method=ROW) for issue in issues)
    models = {"truth": [mixed(records[i]) if records[i] else None for i in range(len(main.ids))]}
    outputs = dict(truth_readings=[dict(id=main.ids[i], text=texts[i]) for i in chosen],
                   likelihoods=[dict(id=main.ids[i], readings=records[i]) for i in chosen],
                   checks=joint_checks({"truth": [models["truth"][i] for i in chosen]}))
    if indices is not None:
        return None, outputs
    rows = {ROW: bayesian_rows(main, models, states, failures, ROW)}
    if task == BAKER:
        rows[ORIGINAL_ROW], outputs["planner_likelihoods"] = btom_planner(main, states, failures)
        rows[PUBLISHED_ROW] = published_btom(main.ids)
    else:
        rows[ORIGINAL_ROW] = published(task, main.ids)
    return rows, outputs
