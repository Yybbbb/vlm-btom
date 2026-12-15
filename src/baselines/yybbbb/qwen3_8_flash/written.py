"""Written scores: one request per trial asks every item; RUNS answers per trial are averaged."""
from vlmbtom.readouts.mental_states import CORRECTION
from vlmbtom.vlm.client import TransportFailure, join, ordered_map

from ..common import check, readable, trial_questions
from .questions import normalize_groups, shown_for, written_request

RUNS = 3  # answers per trial, averaged
ATTEMPTS = 3  # validation attempts per seed
SEED_ROUNDS = 6  # seeds tried per run
ANSWER_TOKENS = 1024  # the reply after any thinking (thinking is not counted in max_tokens)


def ask_written(client, prompt, order, scales, run, position):
    """Return (answers, seed, faults): the first validated answers over seeds run, run + RUNS, ... (SEED_ROUNDS seeds,
    ATTEMPTS validation attempts each), or (None, None, faults). Each ask is at position plus its seed and attempt.
    Refusals and other HTTP errors propagate."""
    faults = []
    for round_ in range(SEED_ROUNDS):
        seed = run + RUNS * round_
        current = prompt
        for attempt in range(1, ATTEMPTS + 1):
            try:
                reply = client.json(current, position=dict(position, seed=seed, attempt=attempt), seed=seed,
                                    max_tokens=ANSWER_TOKENS)
                return check(reply, order, scales), seed, faults
            except TransportFailure as failure:
                faults.append(f"seed {seed}: transport failure: {failure}")
                break
            except (KeyError, TypeError, ValueError) as error:
                faults.append(f"seed {seed} attempt {attempt}: {error}")
                current = join(prompt, CORRECTION.format(attempt=attempt, error=error))
    return None, None, faults


def run_written(client, config, data, prefix):
    trials = data["trials"]
    questions = [trial_questions(data, trial) for trial in trials]

    def job(item):
        index, run = item
        queries, groups = questions[index]
        prompt, order = written_request(prefix, shown_for(config, trials[index]), queries, groups, run)
        scales = {q["tag"]: (q["min"], q["max"]) for q in queries}
        position = dict(stage="baseline/written", trial=str(trials[index]["id"]), run=run)
        answers, seed, faults = ask_written(client, prompt, order, scales, run, position)
        return dict(run=run, seed=seed, items=order, answers=answers, faults=faults)

    # Run-major order: a trial's requests are spread out in time, so each finds the trial's long prefix (instructions
    # and frames) in the service's cache instead of all being sent at once.
    jobs = [(i, run) for run in range(RUNS) for i in range(len(trials))]
    results = dict(zip(jobs, ordered_map(client, job, jobs)))
    records, rows, failures = [], [], []
    for index, trial in enumerate(trials):
        runs = [results[(index, run)] for run in range(RUNS)]
        queries, groups = questions[index]
        notes = []
        if all(r["answers"] for r in runs):
            mean = {q["tag"]: sum(r["answers"][q["tag"]] for r in runs) / RUNS for q in queries}
            rating = normalize_groups(mean, queries, groups, notes)
        else:
            rating = dict.fromkeys(q["tag"] for q in queries)
        records.append(dict(id=trial["id"], runs=runs, rating=rating, notes=notes))
        rows.append({q["tag"]: rating[q["tag"]] for q in data["queries"]})
        for r in runs:
            if not r["answers"]:
                failures.append(dict(kind="no_answer", trial=trial["id"], run=r["run"], faults=r["faults"]))
            elif r["faults"]:
                failures.append(dict(kind="retried_answer", trial=trial["id"], run=r["run"], faults=r["faults"]))
        failures += [dict(kind="uniform_group", trial=trial["id"], reason=note) for note in notes]
    example = [f"## Run {run} (seed {run})\n\n```\n{readable(written_request(prefix, shown_for(config, trials[0]), *questions[0], run)[0])}\n```\n"
               for run in range(RUNS)]
    return records, rows, failures, example
