"""Hand-filled readings, the truth-in-formats case study (ADR 0004; ablations_0_3/hand_filled_readings.py).

Outputs go to outputs/models/<model>[-thinking]/truth_case/ (the case folder; <task>/ per task).

export: draw the trials (hand_filled_readings.select) and save the selection to selection.json in the case folder (an
existing selection must be the same draw), then write one template per selected trial and format to
<folder>/<task>/<trial>/<format>.json. Sends no requests.

check: import every template under <folder> as import does and list, per file, what the component-2 check rejects
and nulls without a reason. Writes nothing, sends no requests.

import: import the selected trials' templates and save them as <task>/readings.json; lists rejected readings. Sends no
requests.

infer: run component 6 of the main model on <task>/readings.json in the run c03-truth-case-2026-12-06-<task>
(every template filled and accepted), writing <task>/inference/. Sends requests; the same command resumes the run.

compare: components 7-8 and the comparison with the batch's VLM readings on the same trials, writing
<task>/comparison/ and the overview summary.md in the case folder. Sends no requests.

translate: scene translation (one_request) of <task>/readings.json in the run c03-truth-case-translation-2026-12-06,
graded against the true scenes, writing <task>/translation/ and the overview. Sends requests; the same command
resumes the run.
"""
import argparse
import json
from pathlib import Path

from vlmbtom.ablations_0_3.drawing import TASKS
from vlmbtom.ablations_0_3.hand_filled_readings import (SELECTION, TRANSLATION_RUN, case_folder, compare, export,
                                                        import_task, infer, output_folder, overview, select,
                                                        selected, total, translate, truth_run)
from vlmbtom.results import save
from vlmbtom.vlm.client import VLMClient


def run_export(folder):
    selection = select()
    path = output_folder() / SELECTION
    if path.is_file() and json.loads(path.read_text()) != json.loads(json.dumps(selection)):
        raise ValueError(f"{path} holds another selection; move it away to draw again")
    save(path, selection)
    counts = export(folder, selection)
    for task, chosen in selection["tasks"].items():
        print(f"{task}: trials {chosen['drawn']} ({chosen['pool_size']} scored), {counts[task]} templates", flush=True)
        for trial, note in chosen["notes"].items():
            print(f"  trial {trial}: {note}", flush=True)
    print(f"{sum(counts.values())} templates under {folder}; selection in {path}", flush=True)


def report(task, rows):
    """Print each template's state: not filled, ok, or what the check rejects and nulls without a reason."""
    counts = dict(unfilled=0, ok=0, rejected=0)
    for row in rows:
        for name, reading in row["readings"].items():
            where = f"{task}/{row['id']}/{name}"
            if reading is None:
                counts["unfilled"] += 1
                continue
            counts["rejected" if reading["rejected"] else "ok"] += 1
            if reading["rejected"] or reading["null_reason_notes"]:
                print(where + (": REJECTED" if reading["rejected"] else ": accepted"), flush=True)
                for note in reading["rejected"] + reading["null_reason_notes"]:
                    print(f"  {json.dumps(note)}", flush=True)
    print(f"{task}: {counts['ok']} accepted, {counts['rejected']} rejected, {counts['unfilled']} not filled", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("export", "check", "import", "infer", "compare", "translate"))
    parser.add_argument("--folder", type=Path, help="Folder of the template files (export, check, import)")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS, help="Tasks (default: all five)")
    args = parser.parse_args()
    if args.action in ("export", "check", "import") and args.folder is None:
        parser.error(f"{args.action} needs --folder")
    if args.action == "export":
        run_export(args.folder)
        return
    for task in args.tasks:
        if args.action in ("check", "import"):
            rows = import_task(args.folder, task, selected(task))
            report(task, rows)
            if args.action == "import":
                save(case_folder(task) / "readings.json", dict(task=task, templates=str(args.folder), rows=rows))
            continue
        rows = json.loads((case_folder(task) / "readings.json").read_text())["rows"] \
            if args.action != "compare" else None
        if args.action == "infer":
            client = VLMClient(run=truth_run(task))
            infer(task, client, rows, case_folder(task) / "inference")
            print(task, client.stats, flush=True)
        elif args.action == "compare":
            compare(task, case_folder(task))
            print(f"{task}: {case_folder(task) / 'comparison/summary.md'}", flush=True)
        else:
            client = VLMClient(run=TRANSLATION_RUN)
            summary = translate(task, client, rows, case_folder(task) / "translation")
            print(task, json.dumps(summary["all"]), client.stats, flush=True)
    if args.action in ("compare", "translate"):
        compared = [task for task in TASKS if (case_folder(task) / "comparison/comparison.json").is_file()]
        if compared:
            total(compared)
        overview()
        print(f"Overview: {output_folder() / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
