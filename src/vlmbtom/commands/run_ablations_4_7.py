"""Run the ablations of components 4-7 on the main model's saved inference (docs/VLM-BToM_组件4-7消融计划.md).

Each ablation replaces one component and compares two rows that differ in that component alone:
- prior (component 5): the main model against the same model with the uniform prior, the original papers' prior;
  no requests;
- inference (component 7): the main model against the same readings, states and priors with the VLM writing each
  reading's posterior directly; one request per reading;
- states (component 4): the main model against the same model with the original papers' variables, coarsened, in
  place of the VLM's (the VLM still writes their priors and state scores); one request per reading, and a few for
  the priors and scores;
- likelihood (component 6, from the original papers' model): the original model against the same model with the
  VLM's joint written likelihood on the truth reading, 15 samples per trial; Wu (the published predictions) and
  Baker's experiment 1 (the authors' planner on the coarsened states, run in Octave; the published full model is a
  reference row);
- thinking (after the components): the main model against the main model run with thinking off; no requests.

The ablations are run with thinking on only (decided Dec 3, 2026): the global switch VLM_THINKING must be 1. The
main model read (outputs/models/<model>-thinking/<task>/mental_states/) is never written; the results go to
<task>/ablations_4_7/<row>/ (ratings.json and the row's own outputs), the rows' scores and the ablations' paired
differences to <task>/ablations_4_7/summary.md, every task's differences to outputs/models/<model>-thinking/
ablations_4_7.md. Every ablation whose row was computed before is scored again beside the ones run now.

--pilot N asks only the first N trials of each task and writes the requests' records and checks to
<task>/ablations_4_7/pilot/<row>/ without scoring; a full run given the pilot's --run reuses its stored replies.
"""
import argparse
import json

from vlmbtom.ablations_4_7 import inference, original_states, planner_likelihood, prior, report, saved, thinking
from vlmbtom.ablations_4_7.report import MAIN, Contrast
from vlmbtom.commands import add_run_option
from vlmbtom.commands.run_task import TASKS
from vlmbtom.config import thinking_setting
from vlmbtom.results import run_folder, save
from vlmbtom.vlm.client import VLMClient

# The tasks of the main model (baker2 is not in it).
MAIN_TASKS = ("wu1", "wu2", "aboody1", "aboody2", "baker1")


def _one(row, compute):
    def rows(main, failures, client, indices=None):
        values, outputs = compute(main, failures, client, indices)
        return None if values is None else {row: values}, outputs
    return rows


def _equal_prior(main, failures, client, indices=None):
    return prior.equal_prior(main, failures), {}


# Each ablation: its rows, the function computing them (main, failures, client, indices) -> ({row: values} or None,
# outputs), its comparison (the VLM's side first) and the tasks it applies to (None: every task).
ABLATIONS = {
    "prior": (("equal_prior",), _one("equal_prior", _equal_prior), Contrast("prior", MAIN, "equal_prior"), None),
    "inference": ((inference.ROW,), _one(inference.ROW, inference.vlm_posterior),
                  Contrast("inference", inference.ROW, MAIN), None),
    "states": ((original_states.ROW,), _one(original_states.ROW, original_states.original_states),
               Contrast("states", MAIN, original_states.ROW), None),
    "likelihood": ((planner_likelihood.ORIGINAL_ROW, planner_likelihood.PUBLISHED_ROW, planner_likelihood.ROW),
                   planner_likelihood.planner_likelihood,
                   Contrast("likelihood", planner_likelihood.ROW, planner_likelihood.ORIGINAL_ROW),
                   planner_likelihood.TASKS_WITH_ORIGINAL),
    "thinking": ((thinking.ROW,), _one(thinking.ROW, thinking.thinking_off), Contrast("thinking", MAIN, thinking.ROW),
                 None),
}
NEEDS_REQUESTS = ("inference", "states", "likelihood")


def run(task, ablations, client, pilot=None):
    """Run the named ablations on task. Return the summary records (report.write), or with pilot (a number of
    trials) the pilot's checks per row."""
    main = saved.load(task)
    out = main.folder / report.OUTPUT
    failures = []
    if pilot is not None:
        result = {}
        for name in ablations:
            names, compute, _, tasks = ABLATIONS[name]
            if tasks is not None and task not in tasks:
                continue
            _, outputs = compute(main, failures, client, list(range(min(pilot, len(main.ids)))))
            for key, value in outputs.items():
                save(out / "pilot" / names[-1] / f"{key}.json", value)
            save(out / "pilot" / names[-1] / "diagnostics.json", failures)
            result[names[-1]] = outputs.get("checks")
        return result
    rows, contrasts = {MAIN: main.rows}, []
    for name, (names, compute, contrast, tasks) in ABLATIONS.items():
        if tasks is not None and task not in tasks:
            continue
        paths = {row: out / row / "ratings.json" for row in names}
        if name in ablations:
            values, outputs = compute(main, failures, client)
            for row, value in values.items():
                rows[row] = value
                save(paths[row], dict(ids=main.ids, row=row, ratings=value))
            for key, value in outputs.items():
                save(out / names[-1] / f"{key}.json", value)
        elif all(paths[row].is_file() for row in (contrast.vlm_side, contrast.other_side) if row != MAIN):
            for row, path in paths.items():
                if not path.is_file():
                    continue
                saved_row = json.loads(path.read_text())
                if saved_row["ids"] != main.ids:
                    raise ValueError(f"{path} is not over every trial of {task}")
                rows[row] = saved_row["ratings"]
        else:
            continue
        contrasts.append(contrast)
    records = report.write(out, main, rows, contrasts, failures)
    save(out / "diagnostics.json", failures)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", choices=MAIN_TASKS, default=MAIN_TASKS,
                        help="Tasks (default: the main model's five)")
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, default=["prior"],
                        help="Ablations to run now (default: prior, which sends no requests)")
    parser.add_argument("--pilot", type=int, help="Ask only the first N trials of each task; no scoring")
    add_run_option(parser)
    args = parser.parse_args()
    if any(task not in TASKS for task in args.tasks):
        parser.error("unknown task")
    if not thinking_setting():
        parser.error("the ablations are run with thinking on only: set VLM_THINKING=1")
    if args.pilot is not None and not set(args.ablations) <= set(NEEDS_REQUESTS):
        parser.error(f"--pilot is for the ablations that send requests: {', '.join(NEEDS_REQUESTS)}")
    client = VLMClient(run=args.run)
    print(f"Run {args.run}. To resume it after a crash, run the same command again with --run {args.run}", flush=True)
    folder = None
    for task in args.tasks:
        result = run(task, args.ablations, client, args.pilot)
        folder = run_folder(task).parent
        if args.pilot is not None:
            for row, checks in result.items():
                print(f"{task} pilot {row}: {json.dumps(checks)}", flush=True)
            continue
        for c in result["contrasts"]:
            print(f"{task} {c['scope']} {c['ablation']}: Δr {c['r'][0]:+.4f} [{c['r'][1]:+.4f}, {c['r'][2]:+.4f}], "
                  f"ΔMAE {c['mae'][0]:+.4f} [{c['mae'][1]:+.4f}, {c['mae'][2]:+.4f}]", flush=True)
    if args.pilot is None:
        path = report.write_overview(folder)
        if path:
            print(f"Wrote {path}", flush=True)
    print(client.stats, flush=True)


if __name__ == "__main__":
    main()
