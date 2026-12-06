"""Run the ablations of components 0-3 on the main model's saved inference.

Each ablation adds rows that differ from the main model in one thing, each compared with the main model:
- value_score (component 0): the formats weighted by exp(V(R)) or the best V(R), for every lambda; no requests;
- rating_agreement (component 0): the format run_task's rating-agreement rule chose per trial (run_task --ablations
  rating_agreement first); no requests here;
- rule_check (component 2): one key-step request per reading, one rules request per trial and one check request per
  reading; six rows (two countings x three epsilons);
- picture_agreement (component 3): one request per reading; six rows;
- whole_reading_match (component 3): two requests per reading (one option question in two orders); one row;
- behaviour_explanation: no requests; one row.
With rule_check and a component 3 check run together, the rows of their combination are added without requests
(rule_check_and_picture_agreement, rule_check_and_whole_reading_match; six rows each).

Thinking follows the global switch VLM_THINKING, which also picks the main model read (outputs/models/<model>[-thinking]/
<task>/mental_states/, never written). The results go to <task>/ablations_0_3/<row>/ (ratings.json) and
<task>/ablations_0_3/<ablation>/ (the ablation's own outputs), the rows' scores and their paired differences from the
main model to <task>/ablations_0_3/summary.md, every task's differences to outputs/models/<model>[-thinking]/
ablations_0_3.md. Every ablation whose rows were computed before is scored again beside the ones run now.

--pilot N asks only the first N trials of each task and writes the checks' outputs to <task>/ablations_0_3/pilot/
<ablation>/ without scoring; a full run given the pilot's --run reuses its stored replies.
"""
import argparse
import json
from typing import Callable, NamedTuple

from vlmbtom.ablations_0_3 import format_choice, reading_weights, report
from vlmbtom.ablations_0_3.report import MAIN, Contrast
from vlmbtom.ablations_4_7 import saved
from vlmbtom.commands import add_run_option
from vlmbtom.commands.infer_mental_states import RATING_AGREEMENT
from vlmbtom.commands.run_task import TASKS
from vlmbtom.results import run_folder, save
from vlmbtom.vlm.client import VLMClient

# The tasks of the main model (baker2 is not in it).
MAIN_TASKS = ("wu1", "wu2", "aboody1", "aboody2", "baker1")


class Ablation(NamedTuple):
    """An ablation's rows and its computation (main, failures, client, indices) -> (rows or None for a pilot,
    outputs, log weightings)."""

    rows: tuple
    compute: Callable


def _without_weights(compute):
    def rows(main, failures, client, indices=None):
        return (*compute(main, failures, client, indices), {})
    return rows


ABLATIONS = {
    "value_score": Ablation(format_choice.VALUE_SELECTIONS, _without_weights(format_choice.value_score)),
    "rating_agreement": Ablation((RATING_AGREEMENT,), _without_weights(format_choice.rating_agreement)),
    **{check: Ablation(reading_weights.weighting_names(check), reading_weights.check_ablation(check))
       for check in reading_weights.CHECKS},
    "behaviour_explanation": Ablation(reading_weights.weighting_names("behaviour_explanation"),
                                      reading_weights.behaviour_explanation),
}
# The combinations of the rule check with each component 3 check, computed when both are run together.
COMBINATIONS = {f"rule_check_and_{check}": check for check in reading_weights.COMPONENT_3_CHECKS}
NEEDS_REQUESTS = reading_weights.CHECKS


def _computed(main, out, name, values, outputs, rows):
    for row, value in values.items():
        rows[row] = value
        save(out / row / "ratings.json", dict(ids=main.ids, row=row, ratings=value))
    for key, value in outputs.items():
        save(out / name / f"{key}.json", value)


def _saved_rows(main, out, names, rows):
    """Add the rows of names saved under out to rows; return False, adding nothing, unless every one is saved."""
    paths = {row: out / row / "ratings.json" for row in names}
    if not all(path.is_file() for path in paths.values()):
        return False
    for row, path in paths.items():
        saved_row = json.loads(path.read_text())
        if saved_row["ids"] != main.ids:
            raise ValueError(f"{path} is not over every trial of {main.task}")
        rows[row] = saved_row["ratings"]
    return True


def run(task, ablations, client, pilot=None):
    """Run the named ablations on task. Return the summary records (report.write), or with pilot (a number of
    trials) the number of readings each check answered, per ablation."""
    main = saved.load(task)
    out = main.folder / report.OUTPUT
    failures = []
    if pilot is not None:
        chosen = list(range(min(pilot, len(main.ids))))
        result = {}
        for name in ablations:
            _, outputs, _ = ABLATIONS[name].compute(main, failures, client, chosen)
            for key, value in outputs.items():
                save(out / "pilot" / name / f"{key}.json", value)
            save(out / "pilot" / name / "diagnostics.json", failures)
            readings = [r for record in outputs["checks"] for rs in record["readings"].values() for r in rs]
            result[name] = dict(readings=len(readings), with_result=sum(r.get("error") is None for r in readings))
        return result
    rows, contrasts, weightings = {MAIN: main.rows}, [], {}
    for name, ablation in ABLATIONS.items():
        if name in ablations:
            values, outputs, logs = ablation.compute(main, failures, client)
            weightings.update(logs)
            _computed(main, out, name, values, outputs, rows)
        elif not _saved_rows(main, out, ablation.rows, rows):
            continue
        contrasts.extend(Contrast(name, row) for row in ablation.rows)
    for name, check in COMBINATIONS.items():
        names = reading_weights.weighting_names(name)
        if "rule_check" in ablations and check in ablations:
            values, outputs, _ = reading_weights.combinations(main, weightings, check, failures)
            _computed(main, out, name, values, outputs, rows)
        elif not _saved_rows(main, out, names, rows):
            continue
        contrasts.extend(Contrast(name, row) for row in names)
    records = report.write(out, main, rows, contrasts, failures)
    save(out / "diagnostics.json", failures)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", choices=MAIN_TASKS, default=MAIN_TASKS,
                        help="Tasks (default: the main model's five)")
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, default=["value_score", "behaviour_explanation"],
                        help="Ablations to run now (default: value_score and behaviour_explanation, which send no "
                             "requests)")
    parser.add_argument("--pilot", type=int, help="Ask only the first N trials of each task; no scoring")
    add_run_option(parser)
    args = parser.parse_args()
    if any(task not in TASKS for task in args.tasks):
        parser.error("unknown task")
    if args.pilot is not None and not set(args.ablations) <= set(NEEDS_REQUESTS):
        parser.error(f"--pilot is for the ablations that send requests: {', '.join(NEEDS_REQUESTS)}")
    client = VLMClient(run=args.run)
    print(f"Run {args.run}. To resume it after a crash, run the same command again with --run {args.run}", flush=True)
    folder = None
    for task in args.tasks:
        result = run(task, args.ablations, client, args.pilot)
        folder = run_folder(task).parent
        if args.pilot is not None:
            for name, counts in result.items():
                print(f"{task} pilot {name}: {json.dumps(counts)}", flush=True)
            continue
        for c in result["contrasts"]:
            print(f"{task} {c['scope']} {c['ablation']} {c['row']}: Δr {c['r'][0]:+.4f} [{c['r'][1]:+.4f}, "
                  f"{c['r'][2]:+.4f}], ΔMAE {c['mae'][0]:+.4f} [{c['mae'][1]:+.4f}, {c['mae'][2]:+.4f}]", flush=True)
    if args.pilot is None:
        path = report.write_overview(folder)
        if path:
            print(f"Wrote {path}", flush=True)
    print(client.stats, flush=True)


if __name__ == "__main__":
    main()
