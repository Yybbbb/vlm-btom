"""Translate run_task's saved readings into their task's scenes (scene translation, for component 3's render and
compare) and grade every translated scene against the trial's true scene.

Scene translation needs only the readings, so this reads run_task's outputs alone (outputs/models/<model>[-thinking]/
<task>/representation/, never written), not the main model's saved inference that run_ablations_0_3 loads first. Each
reading is translated in each mode given (--modes, default both): one request per reading (one_request), or one
request per part of the layout in order (grouped), each with at most one correction. Thinking follows the global
switch VLM_THINKING, which also picks the run folder read.

Writes to <task>/ablations_0_3/scene_translation/: translations.json (per mode, per trial, by format: each reading's
index in run_task and its record), grades.json (per mode, per trial, by format: each record's grade by the built-in
grader), diagnostics.json (corrected and invalid translations) and run.json. --pilot N translates only the first N
trials and writes the same files to <task>/ablations_0_3/scene_translation/pilot/, with pilot set to N, so a pilot
never replaces a full run's files; a full run given the pilot's --run reuses its stored replies.
"""
import argparse

from vlmbtom.ablations_0_3 import report
from vlmbtom.ablations_0_3.drawing import TASKS as DRAWN_TASKS
from vlmbtom.ablations_0_3.scene_translation import MODES, STAGE, saved_inputs, translate_trials
from vlmbtom.ablations_0_3.translation_grader import grade
from vlmbtom.commands import add_run_option, start_run
from vlmbtom.results import run_folder, save
from vlmbtom.vlm.client import VLMClient


def run(task, modes, client, pilot=None):
    """Translate and grade the saved readings of task (every trial, or the first pilot trials) in each of modes, and
    save the outputs. Return, per mode, the number of readings, of translated scenes and of corrected replies."""
    folder = run_folder(task, client.model_id)
    out = folder / report.OUTPUT / STAGE
    if pilot is not None:
        out = out / "pilot"
    given = saved_inputs(task, folder, pilot)
    start_run(out, client.run)
    failures, translations, grades, counts = [], {}, {}, {}
    for mode in modes:
        translations[mode] = translate_trials(client, task, given, mode, failures, dict(task=task))
        grades[mode] = [dict(id=row["id"], readings={name: [grade(task, trial, record) for record in records]
                                                     for name, records in row["readings"].items()})
                        for trial, row in zip(given.trials, translations[mode], strict=True)]
        records = [r for row in translations[mode] for rs in row["readings"].values() for r in rs]
        counts[mode] = dict(readings=len(records), translated=sum(r["scene"] is not None for r in records),
                            corrected=sum(f["kind"] == "corrected_scene_translation" and f["mode"] == mode
                                          for f in failures))
    save(out / "translations.json", dict(ids=given.ids, pilot=pilot, translations=translations))
    save(out / "grades.json", dict(ids=given.ids, pilot=pilot, grades=grades))
    save(out / "diagnostics.json", failures)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", choices=DRAWN_TASKS, default=DRAWN_TASKS,
                        help="Tasks (default: the five with a drawer)")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES),
                        help="Translation modes (default: both)")
    parser.add_argument("--pilot", type=int, help="Translate only the first N trials of each task")
    add_run_option(parser)
    args = parser.parse_args()
    if args.pilot is not None and args.pilot < 1:
        parser.error("--pilot needs a positive number of trials")
    client = VLMClient(run=args.run)
    for task in args.tasks:
        for mode, counts in run(task, args.modes, client, args.pilot).items():
            print(f"{task} {mode}: {counts['translated']} of {counts['readings']} readings translated, "
                  f"{counts['corrected']} after a correction", flush=True)
    print(client.stats, flush=True)


if __name__ == "__main__":
    main()
