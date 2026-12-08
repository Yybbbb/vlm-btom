"""Decision formats, an exploratory ablation of components 0-1 (ablations_0_3/decision_formats.py): the formats and
readings are asked to record the facts that bear on each agent's choices; the rest is the main model's.

Outputs go to outputs/models/<model>[-thinking]/<task>/ablations_0_3/decision_formats/ (baseline/, sample_<n>/). The
main model read is the batch's (hand_filled_readings.BATCH), so thinking must be on (VLM_THINKING=1), as in the batch.

run --sample N: components 0 -> 1 -> 6 of the variant on every trial, readings 0 to --readings - 1 per format (seed =
reading index), in the run c03-explore-dformats-<task> (sample 1) or c03-explore-dformats-s<N>-<task> (--run sets
another, with {task}). Sends requests; the same command resumes the run; exit status 3 when a request failed every
transport attempt (run it again to resend those). With --rebuild it sends nothing: every request is answered from the
reply cache under the sample's source runs (decision_formats.sample_sources: the run, and for sample 1 then
c03-echo-fix-<task>), and a request none of them holds is the transport failure the outputs under --recorded record at
its position (default: the sample's own outputs), or an error.

baseline: the batch with the echo retry, rebuilt from the reply cache (sends nothing;
decision_formats.baseline_sources), with the transport failures the outputs under --recorded record (default: the
baseline's own outputs).

score --sample N: the sample against the baseline, with every reading and per reading (sample_<n>/scores/). score
--baseline: the baseline against the saved batch (baseline/scores/). No requests.

--recorded DIR names a folder holding <task>/ folders in this ablation's layout (representation/, mental_states/).
"""
import argparse
from pathlib import Path

from vlmbtom.ablations_0_3.decision_formats import (BASELINE, build_baseline, run_sample, sample_rebuild_client,
                                                    sample_run, sample_side, score_baseline, score_sample,
                                                    side_folder)
from vlmbtom.commands.run_ablations_0_3 import MAIN_TASKS
from vlmbtom.representation.format_choice.budget import LimitedClient
from vlmbtom.representation.format_choice.comparison import READINGS_PER_FORM


def recorded_folder(recorded, task, side):
    """Return the folder of task's saved outputs whose transport failures may stay: recorded/<task>, which must exist,
    or the side's own outputs."""
    if recorded is None:
        return side_folder(task, side)
    folder = recorded / task
    if not folder.is_dir():
        raise FileNotFoundError(f"no saved outputs of {task} under {recorded}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "baseline", "score"))
    parser.add_argument("--tasks", nargs="+", choices=MAIN_TASKS, default=MAIN_TASKS,
                        help="Tasks (default: the main model's five)")
    parser.add_argument("--sample", type=int, help="The sample (1, 2, ...): run and score")
    parser.add_argument("--readings", type=int, default=READINGS_PER_FORM,
                        help=f"Readings per format, seeds 0 to N - 1 (run; default {READINGS_PER_FORM}, as the batch)")
    parser.add_argument("--run", help="The run name, with {task} (run; default by --sample)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Send nothing: answer every request from the reply cache (run)")
    parser.add_argument("--recorded", type=Path,
                        help="Saved outputs whose transport failures may stay in a rebuild (run --rebuild, baseline)")
    parser.add_argument("--baseline", action="store_true", help="Score the baseline against the saved batch (score)")
    args = parser.parse_args()
    if args.action == "run" and (args.sample is None or args.sample < 1):
        parser.error("run needs --sample N (1, 2, ...)")
    if args.action == "score" and (args.sample is None) == (not args.baseline):
        parser.error("score needs either --sample N or --baseline")
    if args.readings < 1:
        parser.error("--readings must be positive")
    if args.recorded is not None and not (args.action == "baseline" or args.rebuild):
        parser.error("--recorded is for run --rebuild and baseline")
    status = 0
    for task in args.tasks:
        if args.action == "run":
            run = args.run.format(task=task) if args.run else sample_run(task, args.sample)
            if args.rebuild:
                folder = recorded_folder(args.recorded, task, sample_side(args.sample))
                client = sample_rebuild_client(task, args.sample, run, folder)
                print(f"{task}: rebuilding sample {args.sample} from {', '.join(client.sources)}; "
                      f"{len(client.recorded)} transport failures recorded in {folder}", flush=True)
            else:
                client = LimitedClient(run=run)
            failed = run_sample(task, args.sample, client, args.readings)
            if args.rebuild:
                print(f"{task}: answered {dict(client.answered)}; recorded transport failures not met: "
                      f"{len(set(client.recorded) - client.used)}", flush=True)
            else:
                print(task, client.stats, flush=True)
                if failed:
                    status = 3
        elif args.action == "baseline":
            counts = build_baseline(task, recorded_folder(args.recorded, task, BASELINE))
            print(f"{task}: baseline rebuilt: {counts}", flush=True)
        elif args.baseline:
            print("\n".join(score_baseline(task)), flush=True)
        else:
            lines, per_reading = score_sample(task, args.sample)
            print("\n".join(lines + [""] + per_reading), flush=True)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
