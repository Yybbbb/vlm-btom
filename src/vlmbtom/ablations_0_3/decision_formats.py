"""Decision formats, an exploratory ablation of components 0-1: the formats and readings are asked to record the facts
that bear on each agent's choices.

A sample of the ablation differs from the main model in components 0 and 1 alone:
- component 0 (proposal_prompt, propose): the proposal instructions carry DECISION_FACTS right after ACTION_LINE, the
  line that asks for each agent's observed action; and an entry whose own kind carries choices or coordinates
  (FIELD_KINDS) loses an "item_kind" key before proposer.schema_fields, which would otherwise read the entry's kind from
  that key and drop the choices or coordinates the validator accepted (the reading request then fails on an enum
  without choices); propose records those entries as scalar_item_kind_removed;
- component 1 (reading_request, series): the reading request carries DECISION_FILL right before NULL_LINE; and the retry
  after a reply that has no observed value and repeats the description (repeated_description) is ECHO_CORRECTION and
  the template, instead of the main model's "Revise the reading ... Fault: ...".
Everything else is the main model's, reused by import: the batch's saved states (components 4-5 and the state scores),
instruction headers and agent (ablations_4_7.saved), component 6 (the main likelihood, infer_mental_states.
format_models, equal weights over a format's kept readings), and the positions, seeds, max_tokens and thinking budgets
the main model's code sends. run_sample asks one job per trial and format: its proposal, its readings 0 to k - 1 (seed =
reading index) and component 6 on the kept readings, in turn.

The baseline is the batch (hand_filled_readings.BATCH) with the echo retry alone: the batch's proposals, its readings
rebuilt by series with the main model's reading request (comparison.reading_request), and component 6 on the rebuilt
readings (build_baseline). A sample and the baseline therefore differ in the two instructions and the item_kind
handling only. The baseline is always rebuilt from the reply cache (it sends nothing); a reading not retried with
ECHO_CORRECTION must equal the batch's own, and component 6 of an unchanged reading the batch's own record.

A rebuild sends nothing (RebuildClient): every request is answered from the reply cache under an ordered list of source
runs, the provenance of the saved outputs (sample_sources, baseline_sources), and a request none of them holds is a
transport failure again when the saved outputs record one at its position (recorded_transport_failures), or an error.

Scoring (score_sample, score_baseline; no requests) is the exploration's: components 7-8 of both sides at every gamma of
GAMMAS (infer_mental_states.predict, all formats mixed), the best gamma of each side chosen on all trials by the
project's criterion (mean of infer_mental_states.question_fits), evaluation.scoring.score with paired bootstrap
differences, and the main model's wrong answers (wrong_answers) compared across the sides.

Outputs under outputs/models/<model>[-thinking]/<task>/ablations_0_3/decision_formats/:
- baseline/ and sample_<n>/: representation/format_choice.json (proposals), representation/format_choice/<format>.json
  (readings), mental_states/likelihoods.json and mental_states/ids.json (component 6), diagnostics.json and run.json;
- sample_<n>/scores/: the sample against the baseline with every reading (table.md, report.json, summary.md and
  scoring.score's metrics.json, references.json, split_half.json) and, under per_reading/k<k>/, each format restricted
  to its reading k on both sides (per_reading/table.md);
- baseline/scores/: the baseline against the saved batch (the main model), the echo retry's own effect; in its report
  "variant" is the baseline and "baseline" the saved batch.
"""
import json
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from vlmbtom.ablations_0_3.hand_filled_readings import inference_run, load_batch, readings_run
from vlmbtom.ablations_0_3.report import OUTPUT
from vlmbtom.ablations_4_7 import saved
from vlmbtom.commands import start_run
from vlmbtom.commands.infer_mental_states import (CANDIDATE_ORDER, GAMMAS, LIKELIHOODS, MAIN_LIKELIHOOD, MIXED,
                                                  REFERENCE_GAMMA, ROW, format_models, predict, question_fits)
from vlmbtom.commands.run_task import TASKS, instruction_header
from vlmbtom.evaluation.scoring import headline_scopes, participant_targets, scope_tags, score
from vlmbtom.inference import rating_scale
from vlmbtom.readouts import bayesian, forced_choice, likelihood
from vlmbtom.readouts.inputs import stimulus
from vlmbtom.representation.format_choice import comparison, proposer
from vlmbtom.representation.format_choice.comparison import (MAX_OUTPUT_TOKENS, READING_ATTEMPTS, READINGS_PER_FORM,
                                                             observed, recorded_length, render, undetermined_slots,
                                                             validate)
from vlmbtom.representation.format_choice.proposer import (CANDIDATES, CORRECTION, FRAME_CORRECTION, PROPOSAL_ATTEMPTS,
                                                           PROPOSAL_OUTPUT_TOKENS, answer_words, clean_candidate,
                                                           invalid_constant, question_labels, require, schema_fields)
from vlmbtom.results import run_folder, save, save_text
from vlmbtom.vlm.cache import request_key
from vlmbtom.vlm.client import TransportFailure, VLMClient, join, ordered_map

NAME = "decision_formats"
BASELINE = "baseline"
SCORES = "scores"

# Component 0: the added instruction, right after ACTION_LINE in the main model's proposal instructions.
DECISION_FACTS = """Also include entries for the facts that bear on each agent's choices, read from the pictures
by counting cells or steps and by checking lines of sight: the options an agent had at each
point where it chose, and what each option would have cost (distances, steps, detours); what
each action changed for another agent or for the goal (for example whether an object now
blocks a route, and how a route's length changed); and what the agent could and could not
see from where it stood at each such point. These entries record observable consequences
and costs, not mental states.
"""
ACTION_LINE = 'Identify each agent\'s observed action with a read entry whose "actor" is its exact object name.\n'
# The single kinds whose entries carry choices (enum) or coordinates (position, segment).
FIELD_KINDS = ("enum", "position", "segment")

# Component 1: the added instruction, right before NULL_LINE in the main model's reading request.
DECISION_FILL = ("Fill the entries on an agent's options and their costs, on what an action changed for another agent "
                 "or for the goal, and on what an agent could or could not see by working them out from the pictures: "
                 "count cells and steps along each route, check whether a route is blocked and how its length "
                 "changed, and check lines of sight from where the agent stood. ")
NULL_LINE = "Use null for an undetermined observation. "
# The retry after a reply that repeated the description: ECHO_CORRECTION, then the template.
DESCRIPTION_KEYS = ("objects", "frame", "entries")
ECHO_CORRECTION = ("\nRevise the reading using the supplied stimulus and template. Fault: the reply repeated the "
                   "description (objects, frame, entries) instead of the filled template. Do not return the "
                   "description. Return only the filled JSON template, with exactly these keys:\n")
# comparison.series' fault for a reply without an observed value (followed by the values to correct, if any).
NO_OBSERVATION = "every read value is undetermined"
TRANSPORT = "transport failure: "
RECORDED = "recorded transport failure"


# ---- Components 0-1 of the variant ----

def _with_addition(text, anchor, addition, after):
    """Return text with addition right after (or before) anchor, which must occur in text exactly once."""
    if text.count(anchor) != 1:
        raise ValueError(f"the main model's request holds {text.count(anchor)} copies of {anchor!r}, not one")
    return text.replace(anchor, anchor + addition if after else addition + anchor)


def proposal_prompt(form, prefix, questions, banned, shown=None):
    """Return the main model's proposal request (proposer.proposal_prompt) with DECISION_FACTS right after ACTION_LINE,
    which must occur in its text exactly once."""
    prompt = list(proposer.proposal_prompt(form, prefix, questions, banned, shown))
    found = [i for i, piece in enumerate(prompt) if isinstance(piece, str) and ACTION_LINE in piece]
    if len(found) != 1:
        raise ValueError(f"the main model's proposal request holds ACTION_LINE in {len(found)} text pieces, not one")
    prompt[found[0]] = _with_addition(prompt[found[0]], ACTION_LINE, DECISION_FACTS, after=True)
    return prompt


def reading_request(candidate, count, caption=None, question_picture=False):
    """Return the main model's reading request (comparison.reading_request) with DECISION_FILL right before NULL_LINE,
    which must occur in it exactly once."""
    text = comparison.reading_request(candidate, count, caption, question_picture)
    return _with_addition(text, NULL_LINE, DECISION_FILL, after=False)


def propose(client, form, prefix, questions, shown, banned, position):
    """Copy of proposer.propose with its requests built by proposal_prompt and one change: before
    proposer.schema_fields, "item_kind" is removed from the selected candidate's entries whose own kind is one of
    FIELD_KINDS (listed in the details as scalar_item_kind_removed). Every other entry (a series, or a relation with
    an item_kind) is left as the main model's code handles it."""
    prompt = proposal_prompt(form, prefix, questions, banned, shown)
    attempts = []
    best = None
    for attempt in range(PROPOSAL_ATTEMPTS):
        removed = []
        raw = None
        candidate = None
        try:
            raw = client.text(prompt, position=dict(position, stage="format_proposal", format=form, attempt=attempt),
                              max_tokens=PROPOSAL_OUTPUT_TOKENS)
        except TransportFailure as error:
            attempts.append(dict(reason=f"{TRANSPORT}{error}", removed=[]))
            break
        try:
            require(isinstance(raw, str) and raw.strip(), "empty proposal reply")
            data = raw.strip().removeprefix("```json\n").removesuffix("\n```")
            candidate = clean_candidate(json.loads(data, parse_constant=invalid_constant), form, banned, removed)
            reason = None
        except ValueError as error:
            reason = str(error)
        attempts.append(dict(reason=reason, removed=removed))
        if candidate is not None:
            rank = sum("actor" in e for e in candidate["entries"]), len(candidate["entries"])
            if best is None or rank >= best[2]:
                best = attempt, candidate, rank
        if (not removed and reason is None) or attempt == PROPOSAL_ATTEMPTS - 1:
            break
        faults = []
        for loss in removed:
            item = loss["item"]
            label = item.get("name", loss["section"]) if isinstance(item, dict) else loss["section"]
            faults.append(f"{label}: {loss['reason']}")
        if reason:
            faults.append(reason)
        correction = "\n" + CORRECTION + "\n" + "\n".join(faults)
        if any("frame" in fault for fault in faults):
            correction += "\n" + FRAME_CORRECTION
        if raw:
            correction += "\nPrevious reply:\n" + raw
        prompt = join(proposal_prompt(form, prefix, questions, banned, shown), correction)
    selected = best[0] if best else None
    details = dict(attempts=attempts, selected_attempt=selected)
    if best is None:
        return None, details
    # The change: the entries whose own kind carries choices or coordinates keep them through schema_fields.
    scalars = [e["name"] for e in best[1]["entries"] if e["kind"] in FIELD_KINDS and "item_kind" in e]
    for entry in best[1]["entries"]:
        if entry["name"] in scalars:
            del entry["item_kind"]
    details["scalar_item_kind_removed"] = scalars
    candidate, details["ignored_fields"], details["coordinate_overrides"] = schema_fields(best[1])
    return candidate, details


def repeated_description(notes):
    """Return whether a reply's validate notes show that it repeated the description: an extra key named in
    DESCRIPTION_KEYS."""
    return any(n["kind"] == "extra_key" and n["entry"] in DESCRIPTION_KEYS for n in notes)


def echo_retried(sample):
    """Return whether series retried one saved reading with ECHO_CORRECTION: its first reply had no observed value and
    repeated the description."""
    faults = sample["faults"]
    return bool(faults) and faults[0].startswith(NO_OBSERVATION) and repeated_description(
        [n for n in sample["diagnostics"] if n["attempt"] == 1])


def series(client, candidates, stimuli, trials, reading_prefix, stimulus_word, k, *, position, request):
    """Copy of comparison.series (without the rating of the rating-agreement choice) with its requests built by request
    (reading_request; comparison.reading_request for the baseline) and one change: the retry after a reply that has no
    observed value and repeated the description appends ECHO_CORRECTION and the template (the request's last line)
    instead of the main model's correction. Return the rows and the issues by trial, as comparison.series does."""
    def sample(job):
        index, reading = job
        where = dict(position, trial=trials[index]["id"], reading=reading)
        candidate = candidates[index]
        shown = stimuli[index]
        count = shown.frame_count
        text = request(candidate, count, shown.caption, bool(shown.question_parts))
        # The request's last line is the template, as comparison.reading_request writes it.
        template = text.rsplit("\n", 1)[1]
        prompt = join(reading_prefix, shown.parts, text)
        diagnostics = []
        faults = []
        params = dict(max_tokens=MAX_OUTPUT_TOKENS)
        validated = []
        for attempt in range(1, READING_ATTEMPTS + 1):
            notes = []
            echo = False
            try:
                record = validate(client.json(prompt, position=dict(where, stage="format_reading", attempt=attempt),
                                              seed=reading, **params), candidate, count, notes)
                validated.append((attempt, record, notes))
                has_observation = any(map(observed, record.values()))
                problems = [n for n in notes if n["kind"] == "extra_key" or
                            n["kind"] == "undetermined_value" and n["reason"] != "reported_null"]
                if not has_observation:
                    fault = NO_OBSERVATION + (": " + json.dumps(problems) if problems else "")
                    echo = repeated_description(notes)
                elif problems:
                    fault = json.dumps(problems)
                else:
                    fault = None
            except ValueError as error:
                fault = str(error)
            except TransportFailure as error:
                faults.append(f"{TRANSPORT}{error}")
                break
            diagnostics.extend(dict(n, attempt=attempt) for n in notes)
            if not fault:
                break
            faults.append(fault)
            if echo:
                # The change: the retry after a reply that repeated the description.
                prompt = join(prompt, ECHO_CORRECTION + template)
            else:
                prompt = join(prompt, "\nRevise the reading using the supplied stimulus and template. Return the "
                                      "complete JSON object. Fault: " + fault)
        kept = [reply for reply in validated if any(map(observed, reply[1].values()))]
        if not kept:
            return dict(faults=faults, record=None, diagnostics=diagnostics)
        lengths = {entry["name"]: max(recorded_length(entry, values[entry["name"]]) for _, values, _ in validated)
                   for entry in candidate["entries"] if entry["kind"] == "collection"}
        selected_attempt, best, _ = min(kept, key=lambda reply: (
            undetermined_slots(reply[2], candidate, count, lengths), -reply[0]))
        return dict(faults=faults, selected_attempt=selected_attempt, record=best,
                    text=render(best, candidate, stimulus_word), diagnostics=diagnostics)

    jobs = [(i, reading) for i, candidate in enumerate(candidates) if candidate for reading in range(k)]
    samples = dict(zip(jobs, ordered_map(client, sample, jobs), strict=True))
    rows, failures = [], []
    for i, trial in enumerate(trials):
        readings = [samples[i, reading] for reading in range(k)] if candidates[i] else []
        rows.append(dict(id=trial["id"], readings=readings))
        failures.extend(dict(kind="dropped_reading", reading=reading, reason=s["faults"], trial=trial["id"])
                        for reading, s in enumerate(readings) if s["record"] is None)
    return rows, failures


# ---- Rebuilds from the reply cache ----

class CacheMiss(RuntimeError):
    """A rebuild's request that no source run holds and that the saved outputs do not record as a transport failure."""


class _HandedBack:
    """Stands in for a RebuildClient's reply cache: VLMClient.chat finds no reply in it, so it hands every request to
    _request, and gets the reply _request returns back through put and get; nothing is stored."""

    def __init__(self):
        self._replies = {}

    def get(self, key):
        return self._replies.pop(key, None)

    def put(self, key, model_id, response):
        self._replies[key] = response


@dataclass
class RebuildClient(VLMClient):
    """A client that sends nothing. VLMClient.chat builds each request as it would send it; its reply is the one the
    reply cache (opened read-only) holds for the same model, position and body under the first of sources (run names,
    in order) that holds it. A request none of them holds is a transport failure again, with the saved error text, when
    recorded (position name -> error text, recorded_transport_failures) names its position, and CacheMiss otherwise.

    recorded_from names the saved outputs recorded was read from. answered counts the requests by the run that answered
    them (RECORDED for a recorded transport failure); used holds the recorded positions that were met."""

    sources: tuple = ()
    recorded: dict = field(default_factory=dict)
    recorded_from: str = ""

    def __post_init__(self):
        super().__post_init__()
        if not self.sources:
            raise ValueError("a rebuild needs the runs it answers from")
        self._cache = _HandedBack()
        self._store = sqlite3.connect(f"file:{self.settings.cache_path}?mode=ro", uri=True, check_same_thread=False)
        self._store_lock = threading.Lock()
        self._asking = threading.local()
        self.answered = Counter()
        self.used = set()

    def chat(self, messages, *, position, **params):
        self._asking.position = position
        return super().chat(messages, position=position, **params)

    def _request(self, path, body, **_):
        position = self._asking.position
        for run in self.sources:
            key = request_key(self.model_id, run, position, body)
            with self._store_lock:
                row = self._store.execute("SELECT response FROM responses WHERE key = ?", (key,)).fetchone()
                if row is not None:
                    self.answered[run] += 1
                    return json.loads(row[0])
        name = position_name(position)
        if name in self.recorded:
            with self._store_lock:
                self.answered[RECORDED] += 1
                self.used.add(name)
            raise TransportFailure(self.recorded[name])
        raise CacheMiss(f"no reply under {', '.join(self.sources)} and no recorded transport failure at {name}")


def position_name(position):
    """Return a position as VLMClient.chat names it."""
    return json.dumps(position, sort_keys=True, ensure_ascii=False)


def recorded_transport_failures(task, folder):
    """Return the transport failures the outputs of one side of task under folder (this module's layout) record, as
    position name -> error text (without "transport failure: "): proposal attempts, reading attempts and component 6
    attempts. A missing folder records none."""
    failures = {}
    if not folder.is_dir():
        return failures
    for trial in json.loads((folder / "representation/format_choice.json").read_text())["trials"]:
        for form, details in trial["proposals"].items():
            for attempt, record in enumerate(details["attempts"]):
                if (record["reason"] or "").startswith(TRANSPORT):
                    where = dict(task=task, trial=trial["id"], stage="format_proposal", format=form, attempt=attempt)
                    failures[position_name(where)] = record["reason"][len(TRANSPORT):]
    models = json.loads((folder / "mental_states/likelihoods.json").read_text())
    for form in CANDIDATES:
        rows = json.loads((folder / "representation/format_choice" / f"{form}.json").read_text())
        for row, model in zip(rows, models[f"format_choice/{form}/{ROW}"], strict=True):
            for reading, sample in enumerate(row["readings"]):
                for attempt, fault in enumerate(sample["faults"], 1):
                    if fault.startswith(TRANSPORT):
                        where = dict(task=task, format=form, trial=row["id"], reading=reading, stage="format_reading",
                                     attempt=attempt)
                        failures[position_name(where)] = fault[len(TRANSPORT):]
            kept = [reading for reading, sample in enumerate(row["readings"]) if sample["record"] is not None]
            for reading, record in zip(kept, model[0]["readings"] if model else [], strict=True):
                if (record.get("error") or "").startswith(TRANSPORT):
                    # A joint likelihood's faults are those of its earlier attempts (likelihood.joint_reading).
                    where = dict(task=task, likelihood=MAIN_LIKELIHOOD, trial=row["id"], format=form, reading=reading,
                                 stage="joint_likelihood", attempt=len(record["faults"]) + 1)
                    failures[position_name(where)] = record["error"][len(TRANSPORT):]
    return failures


def sample_sources(task, sample, run):
    """Return the runs a rebuild of sample (1, 2, ...) of task answers from, in order: the sample's run and, for sample
    1, which was asked before the echo retry existed, the run its echo retries were asked in afterwards."""
    return (run, f"c03-echo-fix-{task}") if sample == 1 else (run,)


def sample_rebuild_client(task, sample, run, recorded_folder):
    """Return the RebuildClient of a rebuild of sample of task asked as run: answered from sample_sources, with the
    transport failures the sample's outputs under recorded_folder record."""
    return RebuildClient(run=run, sources=sample_sources(task, sample, run),
                         recorded=recorded_transport_failures(task, recorded_folder),
                         recorded_from=str(recorded_folder))


def baseline_sources(task):
    """Return the runs the baseline's rebuild answers from, in order, for component 1 and for component 6: the batch's
    readings run, then the run the echo retries were asked in; the batch's inference run, then the run component 6 of
    the readings the echo retry changed was asked in."""
    return ((readings_run(task), f"c03-echo-fix-batch-{task}"),
            (inference_run(task), f"c03-echofix-batch-{task}-inference"))


# ---- Runs ----

def sample_run(task, sample):
    """Return the run of sample (1, 2, ...) of task: c03-explore-dformats-<task> for sample 1, c03-explore-dformats-
    s<n>-<task> for sample n after it."""
    return f"c03-explore-dformats-{task}" if sample == 1 else f"c03-explore-dformats-s{sample}-{task}"


def side_folder(task, side):
    """Return the folder of one side of task: baseline, or sample_<n> (sample_side)."""
    return run_folder(task) / OUTPUT / NAME / side


def sample_side(sample):
    return f"sample_{sample}"


def load_main(task, model_id):
    """Return the saved main model of task (ablations_4_7.saved) and its component 6 inputs after checking that it is
    the batch's (hand_filled_readings.load_batch) and that model_id's output folder is the batch's; ValueError
    otherwise."""
    folder = load_batch(task)
    if run_folder(task, model_id) != folder:
        raise ValueError(f"the client's model folder is not the batch's {folder}")
    main = saved.load(task, folder)
    return main, saved.readings(main)


def _kept(rows, names):
    """Return, per trial, the kept reading texts and their indices by format, from rows (format -> one row per
    trial)."""
    texts = [{name: [s["text"] for s in rows[name][i]["readings"] if s["record"] is not None] for name in names}
             for i in range(len(rows[names[0]]))]
    indices = [{name: [r for r, s in enumerate(rows[name][i]["readings"]) if s["record"] is not None] for name in names}
               for i in range(len(rows[names[0]]))]
    return texts, indices


def _normal(value):
    """Return value as it reads back from a saved JSON file."""
    return json.loads(json.dumps(value, allow_nan=False))


def _usage(client):
    """Return what diagnostics.json records of client's requests."""
    if isinstance(client, RebuildClient):
        return dict(sources=list(client.sources), recorded_from=client.recorded_from, answered=dict(client.answered),
                    recorded_not_met=sorted(set(client.recorded) - client.used))
    return {key: value for key, value in vars(client.stats).items()
            if key in ("calls", "cache_hits", "seconds", "transport_failures", "rate_limit_retries")
            or key.endswith("_tokens") and key != "live_tokens"}


def _log(*parts):
    print(time.strftime("[%H:%M:%S]"), *parts, flush=True)


def run_sample(task, sample, client, readings=READINGS_PER_FORM):
    """Run components 0 -> 1 -> 6 of the variant on every trial of task as client's run (a client that sends, or a
    RebuildClient) and save sample's outputs (side_folder). Each job, one per trial and format, asks the proposal
    (propose), readings 0 to readings - 1 (series with reading_request) and component 6 of the main model on its kept
    readings, in turn; jobs run in parallel up to VLM_CONCURRENCY. Return the number of requests that failed every
    transport attempt (in a rebuild, the recorded ones)."""
    start = time.monotonic()
    main, source = load_main(task, client.model_id)
    config = TASKS[task]
    module = config.representation
    data = main.data
    trials = data["trials"]
    prefix = instruction_header(data, config.introduction, with_pictures=False)
    stimuli = [stimulus(trial, module) for trial in trials]
    questions = list(forced_choice.choices(data["queries"], data.get("groups", [])))
    out = side_folder(task, sample_side(sample))
    if isinstance(client, RebuildClient):
        save(out / "run.json", dict(rebuilt_from=list(client.sources), recorded_from=client.recorded_from))
    else:
        start_run(out, client.run)
    jobs = [(i, form) for i in range(len(trials)) for form in CANDIDATES]
    done = Counter()
    lock = threading.Lock()

    def job(item):
        i, form = item
        trial = trials[i]
        labels = question_labels(trial, data["queries"], questions)
        candidate, details = propose(client, form, prefix, labels, stimuli[i], answer_words(labels),
                                     dict(task=task, trial=trial["id"]))
        result = dict(candidate=candidate, details=details, row=dict(id=trial["id"], readings=[]), issues=[],
                      model=None, failures=[])
        if candidate is not None:
            rows, issues = series(client, [candidate], [stimuli[i]], [trial], prefix, module.STIMULUS, readings,
                                  position=dict(task=task, format=form), request=reading_request)
            result.update(row=rows[0], issues=[dict(issue, input=f"format_choice/{form}") for issue in issues])
            kept = [r for r, s in enumerate(rows[0]["readings"]) if s["record"] is not None]
            if kept:
                texts = [rows[0]["readings"][r]["text"] for r in kept]
                models = format_models(client, LIKELIHOODS[MAIN_LIKELIHOOD], [trial["id"]], [source.headers[i]], [form],
                                       {form: [[1 / len(kept)] * len(kept)]}, [{form: texts}], [{form: kept}],
                                       main.states, source.agent, result["failures"], ROW,
                                       dict(task=task, likelihood=MAIN_LIKELIHOOD))
                result["model"] = models[form][0]
        with lock:
            done["jobs"] += 1
            done["proposals"] += candidate is not None
            done["readings"] += sum(s["record"] is not None for s in result["row"]["readings"])
            done["posteriors"] += bool(result["model"]) and result["model"][0]["posterior"] is not None
            _log(f"{task} trial {trial['id']} {form}: proposal {'ok' if candidate else 'none'}, "
                 f"{sum(s['record'] is not None for s in result['row']['readings'])} readings kept, posterior "
                 f"{'ok' if result['model'] and result['model'][0]['posterior'] is not None else 'none'} | "
                 f"{done['jobs']}/{len(jobs)} jobs, {client.stats.calls} calls")
        return result

    results = dict(zip(jobs, ordered_map(client, job, jobs), strict=True))
    failures, records = [], []
    for i, trial in enumerate(trials):
        bank, proposals = {}, {}
        for form in CANDIDATES:
            result = results[i, form]
            proposals[form] = result["details"]
            if result["candidate"] is None:
                failures.append(dict(kind="invalid_proposal", trial=trial["id"], candidate=form,
                                     reason=result["details"]["attempts"][-1]["reason"]))
            else:
                bank[form] = result["candidate"]
        records.append(dict(id=trial["id"], candidates=bank, proposals=proposals))
    save(out / "representation/format_choice.json", dict(readings_per_form=readings, trials=records))
    for form in CANDIDATES:
        save(out / "representation/format_choice" / f"{form}.json",
             [results[i, form]["row"] for i in range(len(trials))])
        for i in range(len(trials)):
            failures.extend(results[i, form]["issues"])
    names = sorted(CANDIDATES, key=CANDIDATE_ORDER.index)
    save(out / "mental_states/likelihoods.json",
         {f"format_choice/{name}/{ROW}": [results[i, name]["model"] for i in range(len(trials))] for name in names})
    save(out / "mental_states/ids.json", main.ids)
    for i in range(len(trials)):
        for name in names:
            failures.extend(results[i, name]["failures"])
    save(out / "diagnostics.json", dict(counts=Counter(f["kind"] for f in failures), failures=failures,
                                        requests=_usage(client), wall_seconds=time.monotonic() - start))
    _log(task, f"sample {sample} finished:", dict(done), f"{time.monotonic() - start:.1f}s")
    return sum(client.stats.transport_failures.values())


def build_baseline(task, recorded_folder):
    """Rebuild the baseline of task from the reply cache (sends nothing; baseline_sources) and save it (side_folder):
    the batch's proposals, its readings again by series with comparison.reading_request (so only the echo retry
    changes) and component 6 of the main model on the kept readings, as infer_mental_states asked it (its headers,
    states, agent and positions, equal weights). The transport failures that may stay are those the baseline's outputs
    under recorded_folder record (recorded_transport_failures). Return the counts.

    Raise RuntimeError, saving nothing, when a reading that was not retried with ECHO_CORRECTION differs from the
    batch's, or a component 6 record of an unchanged reading differs from the batch's (beyond its weight)."""
    start = time.monotonic()
    reading_sources, likelihood_sources = baseline_sources(task)
    recorded = recorded_transport_failures(task, recorded_folder)
    reader = RebuildClient(run=reading_sources[0], sources=reading_sources, recorded=recorded,
                           recorded_from=str(recorded_folder))
    main, source = load_main(task, reader.model_id)
    config = TASKS[task]
    data, ids = main.data, main.ids
    batch = main.folder / "representation"
    records = json.loads((batch / "format_choice.json").read_text())["trials"]
    if [record["id"] for record in records] != ids:
        raise ValueError(f"the batch's proposals of {task} are not over the task's trials in data order")
    saved_rows = {form: json.loads((batch / "format_choice" / f"{form}.json").read_text()) for form in CANDIDATES}
    prefix = instruction_header(data, config.introduction, with_pictures=False)
    stimuli = [stimulus(trial, config.representation) for trial in data["trials"]]
    rows, issues = {}, []
    for form in CANDIDATES:
        candidates = [record["candidates"].get(form) for record in records]
        found, dropped = series(reader, candidates, stimuli, data["trials"], prefix, config.representation.STIMULUS,
                                READINGS_PER_FORM, position=dict(task=task, format=form),
                                request=comparison.reading_request)
        rows[form] = _normal(found)
        issues.extend(dict(issue, input=f"format_choice/{form}") for issue in dropped)

    # Component 1: a reading not retried with ECHO_CORRECTION is the batch's own.
    counts = Counter()
    for form in CANDIDATES:
        for row, old in zip(rows[form], saved_rows[form], strict=True):
            for new, before in zip(row["readings"], old["readings"], strict=True):
                if not echo_retried(new):
                    counts["readings_unchanged" if new == before else "readings_CHANGED_without_echo_retry"] += 1
                    continue
                counts["echo_retried"] += 1
                if before["record"] is None:
                    kept = new["record"] is not None
                    counts["echo_retried_dropped_kept" if kept else "echo_retried_still_dropped"] += 1
                elif new["record"] is None:
                    counts["echo_retried_newly_dropped"] += 1
                else:
                    same = new["text"] == before["text"]
                    counts["echo_retried_kept_text_same" if same else "echo_retried_kept_text_changed"] += 1
    if counts["readings_CHANGED_without_echo_retry"]:
        raise RuntimeError(f"{task}: a baseline reading not retried with ECHO_CORRECTION differs from the batch's: "
                           f"{dict(counts)}")

    # Component 6, as infer_mental_states asked it, on the rebuilt readings.
    names = sorted(CANDIDATES, key=CANDIDATE_ORDER.index)
    texts, indices = _kept(rows, names)
    judge = RebuildClient(run=likelihood_sources[0], sources=likelihood_sources, recorded=recorded,
                          recorded_from=str(recorded_folder))
    weights = {name: [[1 / len(texts[i][name]) for _ in texts[i][name]] for i in range(len(ids))] for name in names}
    failures = []
    models = _normal(format_models(judge, LIKELIHOODS[MAIN_LIKELIHOOD], ids, source.headers, names, weights, texts,
                                   indices, main.states, source.agent, failures, ROW,
                                   dict(task=task, likelihood=MAIN_LIKELIHOOD)))
    # A (trial, format) whose kept readings are the batch's has the batch's model; in another, a reading whose text is
    # the batch's has the batch's record but for its weight.
    changed = []
    for name in names:
        for i, trial in enumerate(ids):
            if texts[i][name] == source.texts[name][i] and indices[i][name] == source.indices[name][i]:
                counts["models_unchanged"] += 1
                if models[name][i] != main.models[name][i]:
                    changed.append((trial, name))
                continue
            counts["models_with_changed_readings"] += 1
            old_records = main.models[name][i][0]["readings"] if main.models[name][i] else []
            before = {reading: (text, record) for reading, text, record
                      in zip(source.indices[name][i], source.texts[name][i], old_records, strict=True)}
            new_records = models[name][i][0]["readings"] if models[name][i] else []
            for reading, text, record in zip(indices[i][name], texts[i][name], new_records, strict=True):
                if reading in before and before[reading][0] == text:
                    old = before[reading][1]
                    if {k: v for k, v in record.items() if k != "weight"} != {k: v for k, v in old.items()
                                                                              if k != "weight"}:
                        changed.append((trial, name, reading))
    if changed:
        raise RuntimeError(f"{task}: component 6 of unchanged baseline readings differs from the batch's: "
                           f"{changed[:5]}")

    out = side_folder(task, BASELINE)
    save(out / "representation/format_choice.json", dict(readings_per_form=READINGS_PER_FORM, trials=records))
    for form in CANDIDATES:
        save(out / "representation/format_choice" / f"{form}.json", rows[form])
    save(out / "mental_states/likelihoods.json", {f"format_choice/{name}/{ROW}": models[name] for name in names})
    save(out / "mental_states/ids.json", ids)
    for record in records:
        for form in CANDIDATES:
            if form not in record["candidates"]:
                issues.append(dict(kind="invalid_proposal", trial=record["id"], candidate=form,
                                   reason=record["proposals"][form]["attempts"][-1]["reason"]))
    issues.extend(failures)
    save(out / "diagnostics.json", dict(counts=Counter(f["kind"] for f in issues), failures=issues, checks=counts,
                                        requests=dict(readings=_usage(reader), likelihoods=_usage(judge)),
                                        wall_seconds=time.monotonic() - start))
    save(out / "run.json", dict(rebuilt_from=dict(readings=list(reading_sources), likelihoods=list(likelihood_sources)),
                                recorded_from=str(recorded_folder)))
    return dict(counts, transport_failures=sum(reader.stats.transport_failures.values())
                + sum(judge.stats.transport_failures.values()),
                recorded_not_met=len(set(recorded) - reader.used - judge.used))


# ---- Scoring (no requests) ----

def side_models(folder, main, reading=None):
    """Return one side's component 6 models saved under folder (format -> one model list or None per trial of main),
    with every reading or, given reading k, each format restricted to its reading k (likelihood.mixed of that reading's
    record alone; None where reading k was dropped). Raise ValueError unless the side covers every trial of main."""
    ids = json.loads((folder / "mental_states/ids.json").read_text())
    if ids != main.ids:
        raise ValueError(f"{folder} does not cover every trial of {main.task} in data order")
    models = {}
    for key, rows in json.loads((folder / "mental_states/likelihoods.json").read_text()).items():
        name = key.split("/")[1]
        if reading is None:
            models[name] = rows
            continue
        readings = json.loads((folder / "representation/format_choice" / f"{name}.json").read_text())
        restricted = []
        for trial, model, row in zip(ids, rows, readings, strict=True):
            if row["id"] != trial:
                raise ValueError(f"{folder}: the {name} readings are not in the trials' order")
            if not model:
                restricted.append(None)
                continue
            kept = [r for r, s in enumerate(row["readings"]) if s["record"] is not None]
            records = model[0]["readings"]
            if len(records) != len(kept):
                raise ValueError(f"{folder}: trial {trial} {name} has {len(records)} records for {len(kept)} readings")
            restricted.append(likelihood.mixed([records[kept.index(reading)]]) if reading in kept else None)
        models[name] = restricted
    return models


def wrong_answers(main):
    """Return the main model's wrong answers: each (trial, question) whose human mean is more than half the SD of the
    human means away from the saved main row's prediction rescaled by a linear fit of the human means on the
    predictions, per headline scope over every trial with both. In trial then question order, as dict(trial, tag,
    human_mean, model_rescaled), the two values rounded to 4 decimals."""
    tags = main.tags
    _, means = participant_targets(main.data, main.human)
    predicted = np.array([[np.nan if row is None or row[t] is None else row[t] for t in tags] for row in main.rows],
                         float)
    rescaled = np.full_like(predicted, np.nan)
    wrong = np.zeros_like(predicted, bool)
    for scope in headline_scopes(main.data):
        columns = [tags.index(t) for t in scope_tags(main.data, scope)]
        p, h = predicted[:, columns], means[:, columns]
        ok = np.isfinite(p) & np.isfinite(h)
        b, a = np.polyfit(p[ok], h[ok], 1)
        rescaled[:, columns] = a + b * p
        wrong[:, columns] = ok & (np.abs(h - (a + b * p)) > np.nanstd(h) / 2)
    return [dict(trial=main.ids[i], tag=tags[c], human_mean=round(float(means[i, c]), 4),
                 model_rescaled=round(float(rescaled[i, c]), 4)) for i, c in zip(*np.nonzero(wrong))]


def _rows_at(main, models, failures):
    """Return components 7-8 of models (all formats mixed) at every gamma of GAMMAS, gamma -> rows, and the trials
    predicted from the prior."""
    queries = main.data["queries"]
    questions = list(forced_choice.choices(queries, main.data.get("groups", [])))

    def convert(row, i, answers, gamma=None):
        result = rating_scale(answers, questions, queries)
        if answers is not None and result is None:
            failures.append(dict(kind="zero_distribution_mass", trial=main.ids[i], method=row, gamma=gamma))
        return result

    fallbacks = []
    grid = predict(models, main.states, None, main.ids, {}, convert, [MIXED], gammas=GAMMAS, failures=fallbacks)
    failures.extend(fallbacks)
    return grid[MIXED], {f["trial"] for f in fallbacks}


def _best_gamma(grid, observed_means, questions):
    """Return the gamma whose rows fit best over every trial (mean of question_fits; ties go to the smaller gamma) and
    each gamma's fit."""
    fits = {}
    for gamma, rows in grid.items():
        values = [v for row, truth in zip(rows, observed_means, strict=True) if row
                  for v in question_fits(row, truth, questions)]
        fits[gamma] = float(np.mean(values)) if values else float("-inf")
    return max(sorted(fits), key=lambda g: fits[g]), fits


def _rescaled_errors(main, rows, means):
    """Return |human mean - (a + b * prediction)| per trial and question, a and b fitted per headline scope over every
    trial with both, and each question's threshold, half the SD of the scope's human means."""
    tags = main.tags
    values = np.array([[np.nan if (r is None or r[t] is None) else r[t] for t in tags] for r in rows], float)
    errors = np.full_like(values, np.nan)
    threshold = np.full(len(tags), np.nan)
    for scope in headline_scopes(main.data):
        columns = [tags.index(t) for t in scope_tags(main.data, scope)]
        p, h = values[:, columns], means[:, columns]
        ok = np.isfinite(p) & np.isfinite(h)
        b, a = np.polyfit(p[ok], h[ok], 1)
        errors[:, columns] = np.abs(h - (a + b * p))
        threshold[columns] = np.nanstd(h) / 2
    return errors, threshold


def _has_posterior(models, states):
    return {name: [bool(m) and bayesian.format_posteriors(m, [states], REFERENCE_GAMMA) is not None for m in rows]
            for name, rows in models.items()}


def _only(models, keep):
    return {name: [m if keep[name][i] else None for i, m in enumerate(rows)] for name, rows in models.items()}


def _triple(value):
    if isinstance(value, list):
        return "/".join("—" if x is None else f"{x:.3f}" for x in value)
    return "—" if value is None else f"{value:.3f}"


def compare(main, variant, baseline, out):
    """Score variant against baseline (format -> per-trial models of each side, aligned with main) and save report.json,
    summary.md and scoring.score's files under out; return the report.

    Rows: variant/g1 and baseline/g1 (all formats mixed, gamma = 1); variant/best and baseline/best (each side at its
    best gamma, chosen on all trials); variant/matched_g1 and baseline/matched_g1 (per trial only the formats with a
    posterior on both sides; a trial predicted from the prior there is left out); main/g1 (the saved main row); and
    each side at every gamma. Paired differences: variant minus baseline at g1, best and matched_g1. Wrong answers
    (wrong_answers): each one's rescaled error on each side (_rescaled_errors), improved where the variant's error is
    smaller, no longer wrong where it is at most the threshold; main_rescaled_dump is the main model's rescaled
    prediction as wrong_answers records it."""
    names = sorted(main.models, key=CANDIDATE_ORDER.index)
    queries = main.data["queries"]
    questions = list(forced_choice.choices(queries, main.data.get("groups", [])))
    _, means = participant_targets(main.data, main.human)
    observed_means = [dict(zip(main.tags, row, strict=True)) for row in means]
    failures = []
    grids, fallback = {}, {}
    grids["variant"], fallback["variant"] = _rows_at(main, variant, failures)
    grids["baseline"], fallback["baseline"] = _rows_at(main, baseline, failures)
    with_posterior = dict(variant=_has_posterior(variant, main.states), baseline=_has_posterior(baseline, main.states))
    both = {name: [a and b for a, b in zip(with_posterior["variant"][name], with_posterior["baseline"][name],
                                             strict=True)] for name in names}
    matched_variant, matched_variant_prior = _rows_at(main, _only(variant, both), failures)
    matched_baseline, matched_baseline_prior = _rows_at(main, _only(baseline, both), failures)
    best, fits = {}, {}
    for side in ("variant", "baseline"):
        best[side], fits[side] = _best_gamma(grids[side], observed_means, questions)

    def without(rows, drop=()):
        return [row if main.ids[i] not in drop else None for i, row in enumerate(rows)]

    series_rows = {
        "variant/g1": without(grids["variant"][REFERENCE_GAMMA]),
        "baseline/g1": without(grids["baseline"][REFERENCE_GAMMA]),
        "variant/best": without(grids["variant"][best["variant"]]),
        "baseline/best": without(grids["baseline"][best["baseline"]]),
        "variant/matched_g1": without(matched_variant[REFERENCE_GAMMA], matched_variant_prior),
        "baseline/matched_g1": without(matched_baseline[REFERENCE_GAMMA], matched_baseline_prior),
        "main/g1": without(main.rows),
    }
    for side in ("variant", "baseline"):
        for gamma in GAMMAS:
            series_rows[f"{side}/gamma_{gamma}"] = without(grids[side][gamma])
    contrasts = [("variant/g1", "baseline/g1"), ("variant/best", "baseline/best"),
                 ("variant/matched_g1", "baseline/matched_g1")]
    aligned = {key: [row or dict.fromkeys(main.tags) for row in rows] for key, rows in series_rows.items()}
    scores = score(out, main.data, main.human, aligned, failures, contrasts)

    report = dict(task=main.task, trials=len(main.ids), best_gamma=best, gamma_fits=fits,
                  fallback={k: sorted(map(str, v)) for k, v in fallback.items()}, scopes={})
    for scope in headline_scopes(main.data):
        metrics = scores[scope]["metrics"]
        report["scopes"][scope] = dict(metrics={k: dict(r=metrics[k]["r"], mae=metrics[k]["mae"]) for k in series_rows},
                                       paired=scores[scope]["paired"])
    report["formats_with_posterior"] = dict(
        variant={name: int(sum(with_posterior["variant"][name])) for name in names},
        baseline={name: int(sum(with_posterior["baseline"][name])) for name in names}, trials=len(main.ids))

    errors, threshold = {}, None
    for key in ("variant/g1", "baseline/g1", "main/g1", "variant/best", "baseline/best"):
        errors[key], threshold = _rescaled_errors(main, series_rows[key], means)
    items = []
    for answer in wrong_answers(main):
        i, c = main.ids.index(answer["trial"]), main.tags.index(answer["tag"])
        items.append(dict(trial=answer["trial"], tag=answer["tag"], human=answer["human_mean"],
                          main_rescaled_dump=answer["model_rescaled"],
                          raw={k: (series_rows[k][i] or {}).get(answer["tag"])
                               for k in ("variant/g1", "baseline/g1", "main/g1")},
                          error={k: None if not np.isfinite(e[i, c]) else float(e[i, c]) for k, e in errors.items()},
                          threshold=float(threshold[c])))

    def count(a, b):
        pairs = [(x["error"][a], x["error"][b]) for x in items
                 if x["error"][a] is not None and x["error"][b] is not None]
        return dict(improved=sum(p < q for p, q in pairs), worse=sum(p > q for p, q in pairs), compared=len(pairs))

    def right(key):
        return sum(x["error"][key] is not None and x["error"][key] <= x["threshold"] for x in items)

    report["wrong_answers"] = dict(
        total=len(items), variant_vs_baseline_g1=count("variant/g1", "baseline/g1"),
        variant_vs_main_g1=count("variant/g1", "main/g1"), baseline_vs_main_g1=count("baseline/g1", "main/g1"),
        variant_vs_baseline_best=count("variant/best", "baseline/best"),
        no_longer_wrong=dict(variant_g1=right("variant/g1"), baseline_g1=right("baseline/g1"),
                             main_g1=right("main/g1")),
        items=items)
    report["failures"] = failures
    save(out / "report.json", report)

    lines = [f"# {main.task}: {len(main.ids)} trials; best gamma variant {best['variant']}, baseline "
             f"{best['baseline']}"]
    for scope, block in report["scopes"].items():
        lines.append(f"## {scope}")
        for key in ("variant/g1", "baseline/g1", "variant/best", "baseline/best", "variant/matched_g1",
                    "baseline/matched_g1", "main/g1"):
            m = block["metrics"][key]
            lines.append(f"{key:22s} r={_triple(m['r'])} MAE={_triple(m['mae'])}")
        for key, value in block["paired"].items():
            lines.append(f"{key}: dr={_triple(value['r'])} dMAE={_triple(value['mae'])}")
    w = report["wrong_answers"]
    lines.append(f"wrong answers {w['total']}: variant vs baseline g1 {w['variant_vs_baseline_g1']}; vs main "
                 f"{w['variant_vs_main_g1']}; no longer wrong {w['no_longer_wrong']}")
    lines.append("formats with posterior: " + json.dumps(report["formats_with_posterior"]))
    save_text(out / "summary.md", "\n".join(lines) + "\n")
    return report


TABLE_HEADER = ("| task | scope | variant g1 r / MAE | baseline g1 r / MAE | dr g1 [95% CI] | dMAE g1 [95% CI] | "
                "best gamma v/b | variant best r / MAE | baseline best r / MAE | dr best [95% CI] | "
                "dMAE best [95% CI] |\n" + "|---" * 11 + "|")


def _signed(values):
    return "/".join(f"{x:+.3f}" for x in values)


def _metric(m):
    return f"{m['r'][0]:.3f} / {m['mae'][0]:.2f}"


def table_rows(report, label=""):
    """Return the table rows of one report (compare): per headline scope, both sides at g1 and at their best gamma and
    the paired differences (point/low/high)."""
    rows = []
    for scope, block in report["scopes"].items():
        m, p = block["metrics"], block["paired"]
        g1, best = p["variant/g1 minus baseline/g1"], p["variant/best minus baseline/best"]
        rows.append(f"| {report['task']} | {scope} | {label}{_metric(m['variant/g1'])} | {_metric(m['baseline/g1'])} | "
                    f"{_signed(g1['r'])} | {_signed(g1['mae'])} | {report['best_gamma']['variant']}/"
                    f"{report['best_gamma']['baseline']} | {_metric(m['variant/best'])} | "
                    f"{_metric(m['baseline/best'])} | {_signed(best['r'])} | {_signed(best['mae'])} |")
    return rows


def wrong_line(report):
    w = report["wrong_answers"]
    return (f"{report['task']}: wrong answers {w['total']}; variant vs baseline g1 {w['variant_vs_baseline_g1']}; best "
            f"{w['variant_vs_baseline_best']}; no longer wrong (g1) variant {w['no_longer_wrong']['variant_g1']}, "
            f"baseline {w['no_longer_wrong']['baseline_g1']}, main {w['no_longer_wrong']['main_g1']}")


def _readings_per_form(folder):
    return json.loads((folder / "representation/format_choice.json").read_text())["readings_per_form"]


def score_sample(task, sample):
    """Score sample of task against the baseline (no requests): with every reading under sample_<n>/scores/ and, for
    each reading k, both sides restricted to reading k under scores/per_reading/k<k>/; write table.md and
    per_reading/table.md there and return their lines. Raise ValueError when the sample has another number of readings
    per format than the baseline."""
    main = saved.load(task, load_batch(task))
    baseline = side_folder(task, BASELINE)
    folder = side_folder(task, sample_side(sample))
    readings = _readings_per_form(folder)
    if readings != _readings_per_form(baseline):
        raise ValueError(f"{folder} has {readings} readings per format, the baseline {_readings_per_form(baseline)}")
    out = folder / SCORES
    report = compare(main, side_models(folder, main), side_models(baseline, main), out)
    lines = [f"# {task}: sample {sample} vs the baseline", TABLE_HEADER, *table_rows(report), "", wrong_line(report)]
    save_text(out / "table.md", "\n".join(lines) + "\n")
    per_reading = [f"# {task}: sample {sample} vs the baseline, reading k of each format on both sides", TABLE_HEADER]
    reports = {}
    for k in range(readings):
        reports[k] = compare(main, side_models(folder, main, k), side_models(baseline, main, k),
                             out / "per_reading" / f"k{k}")
        per_reading.extend(table_rows(reports[k], f"k{k}: "))
    per_reading.extend(f"k{k} " + wrong_line(reports[k]) for k in reports)
    save_text(out / "per_reading/table.md", "\n".join(per_reading) + "\n")
    return lines, per_reading


def score_baseline(task):
    """Score the baseline of task against the saved batch (the main model's inference, every reading) under
    baseline/scores/ (no requests): the echo retry's own effect. Check that the saved batch at gamma = 1 scores exactly
    as the saved main row (ValueError otherwise); write table.md and return its lines."""
    main = saved.load(task, load_batch(task))
    folder = side_folder(task, BASELINE)
    batch = {name: list(main.models[name]) for name in sorted(main.models, key=CANDIDATE_ORDER.index)}
    report = compare(main, side_models(folder, main), batch, folder / SCORES)
    for scope, block in report["scopes"].items():
        if block["metrics"]["baseline/g1"] != block["metrics"]["main/g1"]:
            raise ValueError(f"{task} {scope}: the saved batch at gamma 1 does not score as the saved main row")
    lines = [f"# {task}: the baseline vs the saved batch", TABLE_HEADER, *table_rows(report), "", wrong_line(report),
             "check: baseline saved /g1 equals main/g1 exactly in every scope"]
    save_text(folder / SCORES / "table.md", "\n".join(lines) + "\n")
    return lines
