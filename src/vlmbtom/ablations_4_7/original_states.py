"""Component 4's ablation: the VLM's variables replaced by the original papers' variables, coarsened.

Only the state list changes. The main model's component 4 has the VLM list the variables of the agent's mental state
and their levels; here the original papers' variables are given instead, each coarsened to a few levels (the papers'
state spaces are continuous or far too large for one request listing every state), with about as many states as the
VLM listed. Everything after is the main model's own procedure: code enumerates the states; the VLM writes each
level's prior (component 5) and each level's state scores, with the same prompts, runs and seeds; component 6 is the
joint written likelihood on the same readings; components 7-8 are unchanged. Every request is asked at the main
model's stage and indices with the task and ablation "original_states", so that it is told apart from the other
ablations of the same run. The prior and the scores therefore
change with the states, but not the way they are made. The original papers' answer mapping is kept beside the
VLM's scores for comparison only.
"""
import json
import math

from vlmbtom.commands.run_task import TASKS, instruction_header
from vlmbtom.inference import normalize
from vlmbtom.readouts import mental_states
from vlmbtom.readouts.likelihood import joint_checks, joint_reading, mixed
from vlmbtom.readouts.mental_states import (QUESTIONS, SCORE_RUNS, SCORES, SCORES_OUTPUT_TOKENS, InvalidTaskStates,
                                            check_order, check_scores, enumerate_states, question_formats,
                                            variable_prior)
from vlmbtom.results import save
from vlmbtom.vlm.client import TransportFailure, join, ordered_map

from .saved import bayesian_rows, readings

ROW = "original_states"


def _fields(side):
    return dict(
        name=f"{side}_eggs_seen",
        description=f"How many of the eggs in the {side} field Sarah saw the farmer set up, so that she knows whether "
                    "each of those eggs has the prize.",
        ordered=True,
        levels=[f"Sarah saw none of the {side} field's eggs set up",
                f"Sarah saw about a quarter of the {side} field's eggs set up",
                f"Sarah saw about half of the {side} field's eggs set up",
                f"Sarah saw about three quarters of the {side} field's eggs set up",
                f"Sarah saw all of the {side} field's eggs set up"])


def _truck(food):
    return dict(name=f"{food.lower()}_reward",
                description=f"How much Harold likes the food of the {food} truck.",
                ordered=True,
                levels=[f"Harold likes the {food} truck's food a little",
                        f"Harold likes the {food} truck's food a lot"])


_HELP = dict(name="intention", description="What the blue player is trying to do to the red player.", ordered=False,
             levels=["the blue player is trying to help the red player reach the star",
                     "the blue player is trying to hinder the red player from reaching the star"])

# The original papers' variables, coarsened; ORIGINAL_SCORES gives the papers' answer of each level (for comparison).
# - Wu et al. 2023: the blue player helps or hinders (2 states); rating = P(help) x 100.
# - Aboody et al. 2021 (eggs): for each egg, whether Sarah saw it set up (prior 0.5 each); coarsened to the share of
#   each field's eggs she saw, 5 levels per field (25 states, as the VLM's 25).
# - Aboody & Jara-Ettinger 2020 (pirates): how much the pirates know and how much they think the map tells, two
#   continuous quantities; 4 levels each (16 states, as the VLM's 16).
# - Baker et al. 2017 (food trucks): a reward for each truck (7 levels each) and the initial belief over what is in
#   the spot marked "?" (a grid over the simplex); coarsened to 2 reward levels per truck and the step-1/2 grid of the
#   belief (6 points): 48 states (the VLM listed 36; 48 is the main model's bound).
ORIGINAL = {
    "wu1": [_HELP],
    "wu2": [_HELP],
    "aboody1": [_fields("left"), _fields("right")],
    "aboody2": [
        dict(name="pirate_knowledge", description="How much the pirates already know about where the treasure is.",
             ordered=True,
             levels=["the pirates know nothing about where the treasure is",
                     "the pirates know a little about where the treasure is",
                     "the pirates know a lot about where the treasure is",
                     "the pirates know exactly where the treasure is"]),
        dict(name="map_information",
             description="How much information the pirates think the map has about where the treasure is.",
             ordered=True,
             levels=["the pirates think the map has no information about where the treasure is",
                     "the pirates think the map has a little information about where the treasure is",
                     "the pirates think the map has a lot of information about where the treasure is",
                     "the pirates think the map shows exactly where the treasure is"]),
    ],
    "baker1": [
        _truck("Korean"), _truck("Lebanese"), _truck("Mexican"),
        dict(name="initial_belief",
             description="What Harold thought, at the start, was in the spot marked \"?\".",
             ordered=False,
             levels=["Harold was sure the Lebanese truck was there",
                     "Harold was sure the Mexican truck was there",
                     "Harold was sure no truck was there",
                     "Harold thought the Lebanese and the Mexican truck equally likely, and no truck unlikely",
                     "Harold thought the Lebanese truck and no truck equally likely, and the Mexican truck unlikely",
                     "Harold thought the Mexican truck and no truck equally likely, and the Lebanese truck unlikely"]),
    ],
}
ORIGINAL_SCORES = {
    "wu1": {"intention": [100, 0]},
    "wu2": {"intention": [100, 0]},
    "aboody1": {"left_knowledge": [0, 25, 50, 75, 100], "right_knowledge": [0, 25, 50, 75, 100]},
    "aboody2": {"pirate_knowledge": [0, 100 / 3, 200 / 3, 100], "map_knowledge": [0, 100 / 3, 200 / 3, 100]},
    "baker1": {"desire": "reward level on 1-7 (low, high)",
               "belief": [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]},
}


def task_states(client, header, queries, groups, agent, variables, position):
    """Return the task's state record from the given variables: the main model's mental_states.build after its
    component 4 (enumeration, the VLM's priors and state scores with the same prompts, runs and seeds), asked at
    position (the task and ablation) with mental_states' stages."""
    formats, scales = question_formats(queries)
    shown = QUESTIONS.format(questions=json.dumps(formats, ensure_ascii=False, indent=1))
    states = enumerate_states(variables)
    if len(states) > mental_states.MAX_STATES:
        raise ValueError(f"{len(states)} states; the main model allows at most {mental_states.MAX_STATES}")
    try:
        answers = ordered_map(client, lambda v: variable_prior(client, header, agent, v, position), variables)
    except TransportFailure as error:
        raise InvalidTaskStates(f"transport failure: {error}") from None
    priors = {}
    for variable, (probabilities, runs) in zip(variables, answers, strict=True):
        priors[variable["name"]] = dict(probabilities=dict(zip(variable["levels"], probabilities, strict=True)),
                                        runs=runs)
    weights = [math.prod(priors[name]["probabilities"][level] for name, level in state["levels"].items())
               for state in states]
    for state, prior in zip(states, normalize(weights), strict=True):
        state["prior"] = float(prior)
    listing = json.dumps([dict(name=v["name"], description=v["description"], levels=v["levels"]) for v in variables],
                         ensure_ascii=False, indent=1)
    prompt = join(header, shown + SCORES.format(agent=agent, variables=listing))

    def run(repeat):
        try:
            table, faults = mental_states._validated(
                client, prompt, lambda reply: check_scores(reply, variables, scales),
                position=dict(position, stage="state_scores", repeat=repeat), seed=repeat,
                max_tokens=SCORES_OUTPUT_TOKENS, what=f"state scores (repeat {repeat})")
            return dict(repeat=repeat, faults=faults, questions=table, error=None)
        except (InvalidTaskStates, TransportFailure) as error:
            return dict(repeat=repeat, faults=[], questions=None, error=str(error))

    runs = ordered_map(client, run, range(SCORE_RUNS))
    valid = [r for r in runs if r["questions"] is not None]
    if not valid:
        raise InvalidTaskStates("every state-score run failed: " + "; ".join(r["error"] for r in runs))
    for state in states:
        state["answers"] = {
            tag: sum(r["questions"][tag]["table"][tuple(state["levels"][n] for n in r["questions"][tag]["variables"])]
                     for r in valid) / len(valid)
            for tag in scales}
    issues = check_order(states, variables, queries, groups)
    issues += [dict(kind="failed_score_run", repeat=r["repeat"], reason=r["error"]) for r in runs if r["error"]]
    saved_runs = [dict(r, questions=None if r["questions"] is None else {
        tag: dict(variables=q["variables"], scores=[dict(levels=list(k), score=v) for k, v in q["table"].items()])
        for tag, q in r["questions"].items()}) for r in runs]
    return dict(variables=variables, priors=priors, score_runs=saved_runs, states=states, checks=issues)


def original_states(main, failures, client, indices=None):
    """Return the row with the original papers' (coarsened) states (one answer dict or None per trial) and its
    outputs (the state record, component 6's records and checks). With indices, judge only those trials (a pilot):
    the row is then None."""
    inputs = readings(main)
    out = main.folder / "ablations_4_7" / ROW
    archive = out / "task_states.json"
    variables = ORIGINAL[main.task]
    if archive.is_file() and json.loads(archive.read_text())["variables"] == variables:
        record = json.loads(archive.read_text())
    else:
        record = task_states(client, header(main), main.data["queries"],
                             main.data.get("groups", []), inputs.agent, variables, dict(task=main.task, ablation=ROW))
        save(archive, record)
    states = record["states"]
    failures.extend(dict(issue, kind="state_score_check", check=issue["kind"], method=ROW) for issue in record["checks"])
    chosen = range(len(main.ids)) if indices is None else indices
    jobs = [(name, i, j) for name, rows in inputs.texts.items() for i in chosen for j in range(len(rows[i]))]

    def judge(job):
        name, i, j = job
        weight = main.models[name][i][0]["readings"][j]["weight"]
        issues = []
        reading = dict(weight=weight, text=inputs.texts[name][i][j])
        return joint_reading(client, inputs.headers[i], reading, states, inputs.agent, issues,
                             dict(task=main.task, ablation=ROW, trial=main.ids[i], format=name,
                                  reading=inputs.indices[name][i][j])), issues

    records = {name: [[] for _ in main.ids] for name in inputs.texts}
    for (name, i, j), (reading, issues) in zip(jobs, ordered_map(client, judge, jobs), strict=True):
        records[name][i].append(reading)
        failures.extend(dict(issue, trial=main.ids[i], candidate=name, reading_index=j, method=ROW) for issue in issues)
    models = {name: [mixed(rows[i]) if rows[i] else None for i in range(len(main.ids))]
              for name, rows in records.items()}
    chosen_models = {name: [models[name][i] for i in chosen] for name in models}
    outputs = dict(likelihoods={name: [rows[i] for i in chosen] for name, rows in records.items()},
                   checks=dict(joint_checks(chosen_models), states=len(states),
                               original_scores=ORIGINAL_SCORES[main.task]))
    if indices is not None:
        return None, outputs
    return bayesian_rows(main, models, states, failures, ROW), outputs


def header(main):
    """The header of the main model's components 4-5 and state scores: the task's instruction text, no pictures."""
    return instruction_header(main.data, TASKS[main.task].introduction, with_pictures=False)
