"""Rate trial pictures directly (the VLM-alone baseline) and read each trial into the formats it proposes."""

import argparse
from collections import Counter
from typing import NamedTuple
from types import ModuleType

from math import isfinite
from time import monotonic

from vlmbtom.evaluation.scoring import CONSTANT_LABEL, headline_scopes, participant_targets, summary_table, score
from vlmbtom.readouts import forced_choice
from vlmbtom.readouts.inputs import measure_inputs, stimulus
from vlmbtom.representation import wu as wu_representation
from vlmbtom.representation import aboody1
from vlmbtom.representation import aboody2
from vlmbtom.representation import baker1
from vlmbtom.representation import baker2
from vlmbtom.representation.format_choice import comparison as formats
from vlmbtom.representation.format_choice.proposer import answer_words, propose, question_labels, CANDIDATES
from vlmbtom.representation.format_choice.budget import LimitedClient
from vlmbtom.representation.choice import rating_agreement_choice
from vlmbtom.results import rating_agreement_file, save, save_text, run_folder, trial_folder
from vlmbtom.tasks import aboody
from vlmbtom.tasks import baker
from vlmbtom.tasks import wu
from vlmbtom.commands import add_run_option, start_run
from vlmbtom.vlm.client import ordered_map

class TaskConfig(NamedTuple):
    """Configure a task with its loader and representation modules and prompt introduction."""

    loader: ModuleType
    representation: ModuleType
    introduction: str = forced_choice.DEFAULT_INTRO


TASKS = {
    "wu1": TaskConfig(wu, wu_representation),
    "wu2": TaskConfig(wu, wu_representation),
    "aboody1": TaskConfig(aboody, aboody1),
    "aboody2": TaskConfig(aboody, aboody2),
    "baker1": TaskConfig(baker, baker1),
    "baker2": TaskConfig(baker, baker2, "A published paper describes what participants in a psychology experiment were told:"),
}
# Alternatives to component 0's value score that need requests here (the others need none).
ABLATIONS = ("rating_agreement",)
BASELINE = "frames/forced_choice"
RATINGS_NOTE = "Ratings on the participant response scale."


def instruction_header(data, introduction, *, with_pictures):
    """Return the task instructions as the shared prompt prefix.

    Requests that answer the participant questions (with_pictures) carry the instruction pictures in place;
    requests that are parts of the model carry the instruction text alone.
    """
    return forced_choice.header(data["instructions"], introduction,
                                data.get("instruction_images", []) if with_pictures else None)


def missing_counts(ratings):
    """Count the trials of each series with at least one missing answer."""
    return {key: sum(any(value is None for value in row.values()) for row in rows) for key, rows in ratings.items()}


def run(task, run_name, send_baseline_requests=False, trial_ids=None, validity_only=False, ablations=(),
        skip_baseline=False):
    """Rate the trial pictures of task directly (the VLM-alone baseline), then propose each trial's formats
    (component 0) and read the trial into each (component 1), on every trial of the task or on trial_ids, as the
    run named run_name.

    The baseline is rated only with send_baseline_requests, which is required unless validity_only or skip_baseline;
    it is never answered from stored replies (inference can take it from a saved ratings file, infer_mental_states
    --ratings-file). With skip_baseline it is not asked at all (ratings.json then has no frames/forced_choice row, and
    infer_mental_states runs without it).
    With "rating_agreement" in ablations, also rate every valid reading and save each trial's rating-agreement
    format choice (an ablation of component 0's value score). validity_only runs only the proposals and readings
    of the named trials and reports how many trials have no valid reading, without the human data.
    Once the trial IDs are checked, print the run name and save it (start_run). Save artifacts and return None.
    Missing files and malformed records propagate.
    """
    if validity_only and trial_ids is None:
        raise ValueError("Validity checks require explicit trial IDs")
    if skip_baseline and send_baseline_requests:
        raise ValueError("skip_baseline and send_baseline_requests exclude each other")
    if not send_baseline_requests and not validity_only and not skip_baseline:
        raise ValueError("Rating the VLM-alone baseline sends requests: give send_baseline_requests, skip_baseline, "
                         "or validity_only and the baseline from a saved ratings file")
    unknown = set(ablations) - set(ABLATIONS)
    if unknown:
        raise ValueError(f"Unknown ablations {sorted(unknown)}")
    start = monotonic()
    client = LimitedClient(run=run_name)
    config = TASKS[task]
    module = config.representation
    out = trial_folder(run_folder(task, client.model_id), trial_ids)
    data = config.loader.load(task)
    if trial_ids is not None:
        requested = set(map(str, trial_ids))
        trials = [trial for trial in data["trials"] if str(trial["id"]) in requested]
        missing = requested - {str(trial["id"]) for trial in trials}
        if not trials or missing:
            raise ValueError(f"Unknown trial IDs: {sorted(missing)}")
        data = {**data, "trials": trials}
    start_run(out, run_name)
    trials = data["trials"]
    prefix = instruction_header(data, config.introduction, with_pictures=True)
    model_prefix = instruction_header(data, config.introduction, with_pictures=False)
    stimuli = [stimulus(t, config.representation) for t in trials]
    questions = list(forced_choice.choices(data["queries"], data.get("groups", [])))
    # The VLM-alone baseline asks each trial's questions as participants saw them; the model's parts use the task's.
    baseline_questions = [forced_choice.trial_choices(data, trial) for trial in trials]
    wording = {key: data[key] for key in ("instructions", "queries", "groups") if key in data}
    if task in ("wu1", "wu2"):
        wording["displayed"] = {row["id"]: row["displayed_query"] for row in trials}
    # The trials' own questions, which the baseline asks (food trucks: worded for each trial's student).
    trial_wording = {row["id"]: {key: row[key] for key in ("queries", "groups")} for row in trials if "queries" in row}
    if trial_wording:
        wording["trial_questions"] = trial_wording
    save(out / "texts.json", wording)
    failures = []
    rep = out / "representation"

    def propose_trial(job):
        i, form = job
        labels = question_labels(trials[i], data["queries"], questions)
        banned = answer_words(labels)
        return propose(client, form, model_prefix, labels, stimuli[i], banned,
                       position=dict(task=task, trial=trials[i]["id"]))

    jobs = [(i, form) for i in range(len(trials)) for form in CANDIDATES]
    banks = [{} for _ in trials]
    records = [dict(id=t["id"], candidates=bank, proposals={}) for t, bank in zip(trials, banks, strict=True)]
    for (i, form), (candidate, details) in zip(jobs, ordered_map(client, propose_trial, jobs), strict=True):
        records[i]["proposals"][form] = details
        if candidate is None:
            failures.append(dict(kind="invalid_proposal", trial=trials[i]["id"], candidate=form,
                                 reason=details["attempts"][-1]["reason"]))
        else:
            banks[i][form] = candidate
    save(rep / "format_choice.json", dict(readings_per_form=formats.READINGS_PER_FORM, trials=records))

    ratings = {}
    if not validity_only and not skip_baseline:
        frames = [{"frames": (shown.caption, shown.parts if shown.caption else None)} for shown in stimuli]
        ratings = measure_inputs(client, forced_choice.rate, "forced_choice", prefix, baseline_questions, data,
                                 frames, {"frames"}, failures, position=dict(task=task, stage="baseline_rating"))

    rating_agreement = "rating_agreement" in ablations
    quality = {}
    valid_readings = {}
    format_ratings = {}
    for form in CANDIDATES:
        candidates = [bank.get(form) for bank in banks]
        rows, issues = formats.series(client, candidates, stimuli, trials, model_prefix, module.STIMULUS,
                                      formats.READINGS_PER_FORM, (prefix, questions) if rating_agreement else None,
                                      position=dict(task=task, format=form))
        valid_readings[form] = [any(s["record"] is not None for s in row["readings"]) for row in rows]
        if rating_agreement:
            format_ratings[form] = [formats.mean_rating(row) for row in rows]
        quality[form] = formats.quality(candidates, rows)
        quality[form].update(formats.coverage([r["proposals"][form] for r in records], rows, candidates))
        save(rep / "format_choice" / f"{form}.json", rows)
        failures.extend(dict(issue, input=f"format_choice/{form}") for issue in issues)
    save(rep / "format_choice_quality.json", quality)
    if rating_agreement:
        choices = []
        for i, trial in enumerate(trials):
            costs = {f: len(banks[i][f]["entries"]) if f in banks[i] else None for f in CANDIDATES}
            answers = {f: format_ratings[f][i] for f in CANDIDATES}
            selection = rating_agreement_choice(answers, costs, {f: valid_readings[f][i] for f in CANDIDATES}, questions)
            choices.append(dict(id=trial["id"], ratings=answers, **selection))
        save(rating_agreement_file(out), choices)
    save(out / "ratings.json", dict(note=RATINGS_NOTE, ids=[trial["id"] for trial in trials], ratings=ratings))

    missing = missing_counts(ratings)
    if not validity_only:
        human = config.loader.human(task)
        scores = score(out, data, human, ratings, failures, [])
    counts = Counter()
    for issue in failures:
        counts[issue["kind"]] += issue.get("count", 1)
    # Report the client's reply counters and its transport failures by reason.
    usage = {key: value for key, value in vars(client.stats).items()
             if key in ("calls", "transport_failures") or key.endswith("_tokens") and key != "live_tokens"}
    save(out / "diagnostics.json", dict(note=RATINGS_NOTE, counts=counts, failures=failures, requests=usage, trials_with_missing_answers=missing))
    if validity_only:
        summary = "| Format | Trials | Trials without a valid reading |\n| --- | --- | --- |\n"
        summary += "".join(f"| {form} | {len(trials)} | {valid_readings[form].count(False)} |\n" for form in CANDIDATES)
    else:
        _, means = participant_targets(data, human)
        count = sum(any(map(isfinite, row)) for row in means)
        summary = summary_table(scores, count, headline_scopes(data))
        parts = []
        for line in summary.splitlines():
            name = line.split("|")[1].strip()
            if name.startswith("VLM alone"):
                name = BASELINE
            cell = {"Series": "Trials with a missing answer", "---": "---",
                    CONSTANT_LABEL: 0}.get(name, missing.get(name, "—"))
            parts.append(f"{line} {cell} |\n")
        summary = "".join(parts)
    save_text(out / "summary.md", summary)
    print(summary, end="")
    print(task, client.stats, dict(counts), f"{monotonic() - start:.1f}s wall time")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    add_run_option(parser)
    parser.add_argument("--send-baseline-requests", action="store_true",
                        help="Rate the VLM-alone baseline (required unless --validity-only or --skip-baseline)")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="Do not ask the VLM-alone baseline (the model's inference does not need it)")
    parser.add_argument("--trials", nargs="+", help="Only these trial IDs")
    parser.add_argument("--validity-only", action="store_true", help="Run only the named trials' format proposals and readings and report them")
    parser.add_argument("--ablations", nargs="+", choices=ABLATIONS, default=(),
                        help="rating_agreement also rates every reading and saves the rating-agreement format choice (off by default)")
    args = parser.parse_args()
    if args.validity_only and not args.trials:
        parser.error("--validity-only requires --trials")
    if args.skip_baseline and args.send_baseline_requests:
        parser.error("--skip-baseline and --send-baseline-requests exclude each other")
    if not args.send_baseline_requests and not args.validity_only and not args.skip_baseline:
        parser.error("give --send-baseline-requests, --skip-baseline, or --validity-only and the baseline from a saved "
                     "ratings file (infer_mental_states --ratings-file)")
    run(args.task, args.run, args.send_baseline_requests, args.trials, args.validity_only, args.ablations,
        args.skip_baseline)


if __name__ == "__main__":
    main()
