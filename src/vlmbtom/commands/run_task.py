"""Compare direct ratings from trial pictures and scene representations."""

import argparse
from collections import Counter
import json
from typing import NamedTuple
from types import ModuleType

from math import isfinite
from time import monotonic

from vlmbtom.heldout import log_scoring, split_options
from vlmbtom.evaluation.scoring import summary_table, score
from vlmbtom.readouts import forced_choice
from vlmbtom.readouts.inputs import combined_inputs, frame_input, inputs, measure_inputs, response_screen
from vlmbtom.representation import wu as wu_world
from vlmbtom.representation import aboody1
from vlmbtom.representation import aboody2
from vlmbtom.representation import baker1
from vlmbtom.representation import baker2
from vlmbtom.representation.world import RejectedReading
from vlmbtom.representation.quantity_code import comparison as quantities
from vlmbtom.representation.format_choice import comparison as formats
from vlmbtom.representation.format_choice.proposer import answer_words, propose, question_labels, FORMS, CANDIDATES
from vlmbtom.representation.format_choice.budget import LimitedClient
from vlmbtom.representation.choice import choice_by_value, selections, subset_fit_omission
from vlmbtom.representation.comparison import prepare
from vlmbtom.evaluation.scoring import participant_targets
from vlmbtom.results import choice_file, save, save_text, run_folder, trial_folder
from vlmbtom.scene_reading.wu import reader
from vlmbtom.scene_reading.wu import pixel_check
from vlmbtom.tasks import aboody
from vlmbtom.tasks import baker
from vlmbtom.tasks import wu
from vlmbtom.vlm.client import MissingCachedRequest, VLMClient, collect_missing_options, option_orders, ordered_map

class TaskConfig(NamedTuple):
    """Configure a task with its loader and representation modules, stimulus frame_limit,
    prompt introduction and saved reader_arm (None for the Wu frame reader).
    """

    loader: ModuleType
    representation: ModuleType
    frame_limit: int
    introduction: str = forced_choice.DEFAULT_INTRO
    reader_arm: str | None = None


WU_FRAME_LIMIT = 12


TASKS = {
    "wu1": TaskConfig(wu, wu_world, WU_FRAME_LIMIT),
    "wu2": TaskConfig(wu, wu_world, WU_FRAME_LIMIT),
    "aboody1": TaskConfig(aboody, aboody1, 1, reader_arm="candidate_crops"),
    "aboody2": TaskConfig(aboody, aboody2, 1, reader_arm="numbered_candidates"),
    "baker1": TaskConfig(baker, baker1, 8, reader_arm="candidate_crops"),
    "baker2": TaskConfig(baker, baker2, 1, "A published paper describes what participants in a psychology experiment were told:",
                         reader_arm="cell_labels_path_refinement"),
}
DESIGNS = {
    "quantity_code": (quantities.generate, quantities.render, len),
    "format_choice": None,
}
DEFAULT_INPUTS = {
    "forced_choice": ("frames", "scene_text"),
}


def tool_inputs(candidates, overrides, aliases=None, *, designs=DESIGNS):
    """Resolve default input sets with signed comma-separated input:tool overrides. Invalid pairs raise ValueError."""
    table = {tool: set(names) for tool, names in DEFAULT_INPUTS.items()}
    table["forced_choice"].update(candidates)
    available = set(designs) | set().union(*table.values())
    if "quantity_code" in designs:
        available.add("frames+quantity_code")
    aliases = aliases or {}
    table = {tool: {aliases.get(name, name) for name in names} for tool, names in table.items()}
    for pair in overrides.split(",") if overrides else ():
        name, _, tool = pair.lstrip("+-").partition(":")
        if tool not in table or name not in available:
            raise ValueError(f"Unsupported {pair}. Accepted inputs: {sorted(available)}. Tool: forced_choice")
        name = aliases.get(name, name)
        if pair.startswith("-"):
            table[tool].discard(name)
        else:
            table[tool].add(name)
    return table


CONTROLS = ("frames", "scene_text")
TOOL_NOTE = "Ratings on the participant response scale."


def read(client, data, module, source, folder, failures):
    """Return scenes and worlds for data using module, client and source. Save reader records in folder and log failures."""
    task = data["task"]
    episodes = None
    if source == "reader" and task in ("wu1", "wu2"):
        records, definitions = wu.trials(int(task[-1]))
        selected = {trial["id"] for trial in data["trials"]}
        records = [record for record in records if record["num"] in selected]
        with collect_missing_options() as uncovered:
            episodes = reader.read_trials(client, records, folder)
        # Uncovered calls follow the episode order.
        calls = iter(uncovered)
        missing_by_trial = {
            number: [next(calls) for _ in range(episode["uncovered_calls"])]
            for number, episode in episodes.items()
        }
        # The checker compares episodes in their saved JSON form.
        pixel_check.compare(int(task[-1]), folder.parent, records, json.loads(json.dumps(episodes)), definitions)
    scenes = []
    worlds = []
    for trial in data["trials"]:
        location = trial["id"]
        try:
            if source == "truth":
                scene = trial["truth"]
                if task == "aboody2" and "picture" in scene:
                    scene = scene["picture"]
            elif episodes is not None:
                episode = episodes[trial["id"]]
                if episode.get("uncovered_calls"):
                    failures.append(dict(kind="uncovered_options", trial=trial["id"], task=task,
                                         count=episode["uncovered_calls"], missing_options=missing_by_trial[trial["id"]],
                                         reason="reader option letters missing"))
                if episode.get("colour_passed") is False:
                    failures.append(dict(kind="colour_check", trial=trial["id"], task=task,
                                         reason="reader colour confidence below threshold"))
                scene = module.episode_scene(episode)
            else:
                arm = TASKS[task].reader_arm
                filename = f"{trial['id']}.json"
                location = folder / arm / filename
                record = json.loads(location.read_text())
                if record["scene"] is None:
                    raise RejectedReading(record["failure"])
                scene = record["scene"]
                if task == "aboody2" and "via_map" in scene:
                    scene = aboody.pirate_picture(scene, record["grid"])
            world = module.world(scene)
        except RejectedReading as error:
            failures.append(dict(kind="unusable_scene", task=task, trial=trial["id"], reason=str(error)))
            scene = world = None
        except (ValueError, KeyError, TypeError) as error:
            error.add_note(f"While reading {task} scene {location}")
            raise
        scenes.append(scene)
        worlds.append(world)
    return scenes, worlds


def missing_baseline(client, data, config, prefix, questions):
    """Check both orders independently so every missing baseline key is reported."""
    missing = []
    for trial in data["trials"]:
        caption, frames = frame_input(trial["images"], config.frame_limit, config.representation)
        block, images = response_screen(caption, frames, trial)
        if block is None:
            continue
        for question, options, tags, _ in questions:
            for order in option_orders(options, forced_choice.OPTION_ROTATIONS):
                try:
                    client.score_options(prefix + block + "\n\n" + question, order, image=images, rotations=1)
                except MissingCachedRequest:
                    missing.append(dict(trial=trial["id"], question=tags, order=order))
    return missing


def save_design_choice(folder, design, decisions, ratings_path):
    """Publish the choices and matching baseline location for downstream runs."""
    save(choice_file(folder, design), dict(decisions=decisions, ratings_file=str(ratings_path.relative_to(folder))))


def saved_fit_choice(development, design):
    path = choice_file(development, design)
    if not path.is_file():
        return None, f"Missing development file {path}."
    winner = json.loads(path.read_text())["decisions"].get(design, {}).get("chosen")
    return winner, None if winner else f"No saved {design} winner in {path}."


def midpoint_counts(ratings, failures, decisions, chosen, trials, task):
    """Count distinct trials with a missing-input fallback, including inherited fit rows."""
    midpoint_ids = {key: set() for key in ratings}
    for issue in failures:
        if issue["kind"] == "missing_input":
            key = f"{issue['input']}/{issue['method']}"
            if key in midpoint_ids:
                midpoint_ids[key].add(issue["trial"])
    for design, winner in chosen.items():
        decision = decisions[design]
        names = decision["left_out"] if decision["source_task"] == task else [winner] * len(trials)
        for suffix, winners in (("chosen_by_fit", [winner] * len(trials)), ("chosen_by_fit_left_out", names)):
            key = f"{design}/{suffix}/forced_choice"
            if key in midpoint_ids:
                midpoint_ids[key] = {t["id"] for t, name in zip(trials, winners, strict=True)
                                     if t["id"] in midpoint_ids.get(f"{design}/{name}/forced_choice", set())}
    return {key: len(ids) for key, ids in midpoint_ids.items()}


def run(task, source, cache_only, overrides=None, send_baseline_requests=False, designs=None, trial_ids=None, validity_only=False, heldout=False):
    """Compare representations for task on scenes from source with cache_only request policy.

    Apply signed input/tool overrides when given. Save artifacts and return
    None. Explicit reader rejections are logged per trial. Missing files,
    malformed records and cache misses propagate.
    """
    split = split_options(task, heldout)
    if heldout and (trial_ids is not None or validity_only):
        raise ValueError("Held-out confirmation requires the full split")
    start = monotonic()
    enabled = dict(DESIGNS) if designs is None else {key: DESIGNS[key] for key in designs}
    if overrides:
        candidate_names = [f"quantity_code/seed-{seed}" for seed in quantities.PROPOSAL_SEEDS
                           if "quantity_code" in enabled]
        tool_inputs(candidate_names, overrides, designs=enabled)
    picture_design = "format_choice" in enabled and enabled["format_choice"] is None
    client = LimitedClient(cache_only=cache_only) if picture_design else VLMClient(cache_only=cache_only)
    config = TASKS[task]
    module = config.representation
    full_run = run_folder(task, source, client.model_id, heldout=heldout)
    out = trial_folder(full_run, trial_ids)
    data = config.loader.load(task, **split)
    if trial_ids is not None:
        requested = set(map(str, trial_ids))
        trials = [trial for trial in data["trials"] if str(trial["id"]) in requested]
        missing = requested - {str(trial["id"]) for trial in trials}
        if not trials or missing:
            raise ValueError(f"Unknown development trial IDs: {sorted(missing)}")
        data = {**data, "trials": trials}
    trials = data["trials"]
    prefix = forced_choice.header(data["instructions"], config.introduction)
    questions = list(forced_choice.choices(data["queries"], data.get("groups", [])))
    if validity_only and (set(enabled) != {"format_choice"} or trial_ids is None):
        raise ValueError("Validity checks require format_choice and explicit development trial IDs")
    decisions = {}
    source_folder = None
    if task == "wu2" and not (trial_ids is not None and set(enabled) == {"format_choice"}):
        source_run = run_folder("wu1", source, client.model_id)
        source_folder = source_run / "representation"
        for design in enabled:
            path = choice_file(source_run, design)
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Run run_task wu1 with {design}.")
            source_choices = json.loads(path.read_text())["decisions"]
            if not decisions:
                decisions = source_choices.copy()
            decisions[design] = source_choices[design]
            if not decisions[design].get("chosen"):
                raise ValueError(f"No {design} winner in {path}. Run run_task wu1 with {design}.")
        bank = source_folder / "quantity_code.json"
        if "quantity_code" in enabled and not bank.is_file():
            raise FileNotFoundError(f"Missing {bank}. Run run_task wu1 with quantity_code.")
    frame_overrides = ",".join(pair for pair in (overrides or "").split(",")
                               if pair.lstrip("+-") == "frames:forced_choice")
    use_frames = "frames" in tool_inputs((), frame_overrides)["forced_choice"]
    cached_scene_reader = (source == "reader" and config.reader_arm is None and
                           picture_design and len(enabled) == 1 and trial_ids is None)
    baseline = client
    if not send_baseline_requests and not validity_only and (use_frames or cached_scene_reader):
        baseline = VLMClient(cache_only=True)
    if use_frames and not send_baseline_requests and not validity_only:
        missing = missing_baseline(baseline, data, config, prefix, questions)
        if missing:
            raise RuntimeError("Missing frames/forced_choice requests: " + json.dumps(missing))
    wording = {key: data[key] for key in ("instructions", "queries", "groups") if key in data}
    if task in ("wu1", "wu2"):
        wording["displayed"] = {row["id"]: row["displayed_query"] for row in trials}
    save(out / "texts.json", wording)
    failures = []
    rep = out / "representation"
    if picture_design:
        pictures = [frame_input(t["images"], config.frame_limit, module) for t in trials]

        def propose_trial(job):
            i, form = job
            labels = question_labels(trials[i], data["queries"], questions)
            banned = answer_words(labels)
            return propose(client, form, prefix, labels, pictures[i][1], banned)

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
    if validity_only:
        scenes, worlds = [None] * len(trials), [None] * len(trials)
    else:
        scene_client = baseline if cached_scene_reader else client
        reading_root = full_run if config.reader_arm else out
        scenes, worlds = read(scene_client, data, module, source, reading_root / "reading", failures)
    requested_designs = tuple(enabled)
    omitted = []
    if heldout:
        development = run_folder(task, source, client.model_id)
        source_folder = development / "representation"
        if "quantity_code" in enabled and not (source_folder / "quantity_code.json").is_file():
            omitted.append("All quantity_code rows require development representation/quantity_code.json.")
            enabled.pop("quantity_code")
    texts, sizes = prepare(client, data, module, prefix, scenes, worlds, {k:v for k,v in enabled.items() if v is not None}, rep, source_folder, failures)

    trial_inputs = []
    for trial, scene, world, candidates in zip(trials, scenes, worlds, texts, strict=True):
        trial_inputs.append({name: (block, images)
                             for name, block, images in inputs(trial["images"], scene, world, candidates,
                                                              config.frame_limit, module)})

    def measure(method, allowed, rating_client=client):
        """Rate allowed inputs with method. Return series mapped to aligned trial ratings. Request errors propagate."""
        return measure_inputs(rating_client, forced_choice.rate, method, prefix, questions, data, trial_inputs,
                              allowed, CONTROLS, failures)

    table = tool_inputs(texts[0], overrides)
    first = set() if validity_only else table["forced_choice"].intersection(trial_inputs[0])
    ratings = measure("forced_choice", first & {"frames"}, rating_client=baseline)
    ratings.update(measure("forced_choice", first - {"frames"}))
    if "quantity_code" in sizes:
        proposal_mean = []
        unusable = {(issue["trial"], issue["input"], tag)
                    for issue in failures if issue.get("method") == "forced_choice"
                    and issue["kind"] in ("missing_input", "uncovered_options")
                    for tag in issue["tags"]}
        for i, trial in enumerate(trials):
            row = {}
            for query in data["queries"]:
                tag = query["tag"]
                values = []
                for name in sizes["quantity_code"]:
                    candidate = f"quantity_code/{name}"
                    series = ratings.get(f"{candidate}/forced_choice")
                    if series and (trial["id"], candidate, tag) not in unusable and isfinite(series[i][tag]):
                        values.append(series[i][tag])
                    else:
                        failures.append(dict(kind="omitted_proposal_rating", trial=trial["id"],
                                             candidate=name, question=tag))
                row[tag] = sum(values) / len(values) if values else None
            proposal_mean.append(row)
        ratings["quantity_code/mean_of_proposals/forced_choice"] = proposal_mean
    quality = {}
    valid_readings = {}

    def read_form(form, thinking=False):
        name = form + ("_read_with_thinking" if thinking else "")
        candidates = [bank.get(form) for bank in banks]
        rows, values, issues = formats.series(client, candidates, pictures, trials, prefix, questions,
                                               module.STIMULUS, formats.THINKING_READINGS_PER_FORM if thinking else formats.READINGS_PER_FORM, thinking)
        valid_readings[name] = [any(s["record"] is not None for s in row["readings"]) for row in rows]
        quality[name] = formats.quality(candidates, rows)
        quality[name].update(formats.coverage([r["proposals"][form] for r in records], rows, candidates))
        key = f"format_choice/{name}"
        save(rep / "format_choice" / f"{name}.json", rows)
        ratings[f"{key}/forced_choice"] = values
        failures.extend(dict(issue, input=key, method="forced_choice") for issue in issues)

    if picture_design:
        for form in CANDIDATES:
            read_form(form)
        value_choices = []
        value_ratings = []
        for i, trial in enumerate(trials):
            predictions = {f: ratings[f"format_choice/{f}/forced_choice"][i] for f in CANDIDATES}
            costs = {f: len(banks[i][f]["entries"]) if f in banks[i] else None for f in CANDIDATES}
            valid = {f: valid_readings[f][i] for f in CANDIDATES}
            selection = choice_by_value(predictions, costs, valid, questions)
            value_choices.append(dict(id=trial["id"], **selection))
            winner = selection["chosen"]
            if winner is None:
                issues = []
                value_ratings.append(forced_choice.rate(client, prefix, None, None, questions, issues))
                failures.extend(dict(issue, trial=trial["id"], input="format_choice/chosen_by_value",
                                     method="forced_choice") for issue in issues)
            else:
                value_ratings.append(predictions[winner])
        ratings["format_choice/chosen_by_value/forced_choice"] = value_ratings
        sizes = {"format_choice": {f: sum(len(bank[f]["entries"]) for bank in banks if f in bank) for f in FORMS}, **sizes}
    chosen = {}
    if validity_only or heldout:
        means = []
    else:
        human = config.loader.human(task, **split)
        _, means = participant_targets(data, human)
    observed = [dict(zip((q["tag"] for q in data["queries"]), row, strict=True)) for row in means]
    fit_omission = subset_fit_omission(trial_ids) if task != "wu2" else None
    for design, counts in sizes.items():
        if fit_omission:
            omitted.append(f"{design} fit rows. {fit_omission}")
            decisions[design] = {}
            continue
        if trial_ids is not None and design == "format_choice":
            # A named-trial check evaluates the per-trial value rule only.
            decisions[design] = {}
            continue
        predictions = {name: ratings[f"{design}/{name}/forced_choice"] for name in counts if f"{design}/{name}/forced_choice" in ratings}
        if heldout:
            winner, reason = saved_fit_choice(development, design)
            if winner not in predictions:
                decisions[design] = {}
                rows = ("chosen_by_fit, chosen_by_fit_left_out and the winner’s thinking read"
                        if design == "format_choice" else "chosen_by_fit_left_out and winner-dependent inputs")
                omitted.append(f"{design} {rows}. {reason or f'No forced-choice ratings for {winner}.'}")
                continue
            decisions[design] = dict(chosen=winner, source_task=task, source_split="dev",
                                     trial_ids=[t["id"] for t in trials], left_out=[winner] * len(trials))
        elif design == "format_choice" and task != "wu2" and not any(counts.values()):
            decisions[design] = {}
            failures.append(dict(kind="omitted_fit_series", design=design, reason="No usable schema for any fit candidate."))
            continue
        if not heldout and task != "wu2" and not any(any(map(isfinite, row)) for row in means):
            decisions[design] = {}
            failures.append(dict(kind="omitted_fit_series", design=design, reason="No finite participant means."))
            continue
        if not heldout and task != "wu2":
            decisions[design] = selections(predictions, counts, observed, questions)
            decisions[design]["source_task"] = task
            decisions[design]["trial_ids"] = [trial["id"] for trial in trials]
        decision = decisions[design]
        chosen[design] = decision["chosen"]
        names = (decision["left_out"] if decisions[design]["source_task"] == task else
                 [decision["chosen"]] * len(trials))
        if all(name in predictions for name in names):
            ratings[f"{design}/chosen_by_fit_left_out/forced_choice"] = [
                predictions[name][i] for i, name in enumerate(names)
            ]
        else:
            failures.append(dict(kind="omitted_fit_series", design=design,
                                 reason="The tool override excluded a transferred fit winner."))
    if picture_design:
        decisions["format_choice"]["by_value"] = value_choices
        if "format_choice" in chosen:
            ratings["format_choice/chosen_by_fit/forced_choice"] = ratings[f"format_choice/{chosen['format_choice']}/forced_choice"]
            read_form(chosen["format_choice"], thinking=True)
        save(rep / "format_choice_quality.json", quality)
    published = decisions
    if designs is not None and set(requested_designs) != set(DESIGNS):
        out = out / "designs" / "+".join(sorted(requested_designs))
        save(out / "choice.json", decisions)
        if picture_design:
            path = rep / "choice.json"
            existing = json.loads(path.read_text()) if path.exists() else {}
            published = {**decisions, **{k: v for k, v in existing.items() if k not in decisions}}
            save(path, published)
    else:
        save(rep / "choice.json", decisions)

    selected = set()
    for design, name in chosen.items():
        selected.update((f"frames+{design}", f"{design}/{name}"))
    for row, candidates in zip(trial_inputs, texts, strict=True):
        pictures = row["frames"][1]
        row.update(combined_inputs(candidates, {k:v for k,v in chosen.items() if f"{k}/{v}" in candidates}, pictures))
    aliases = {design: f"{design}/{name}" for design, name in chosen.items()}
    if not validity_only:
        eligible = tool_inputs(texts[0], overrides, aliases)["forced_choice"]
        ratings.update(measure("forced_choice", eligible - first))
    save(out / "ratings.json", dict(note=TOOL_NOTE, ids=[trial["id"] for trial in trials], ratings=ratings))
    for design in requested_designs:
        if design in decisions:
            save_design_choice(rep.parent, design, published, out / "ratings.json")

    contrasts = [(series, "frames/forced_choice") for series in sorted(ratings)
                 if series.rsplit("/", 1)[0] in selected and "frames/forced_choice" in ratings]
    if heldout:
        human = config.loader.human(task, **split)
    if not validity_only:
        scores = score(out, data, human, ratings, failures, contrasts)
    midpoints = midpoint_counts(ratings, failures, decisions, chosen, trials, task)
    counts = Counter()
    for issue in failures:
        counts[issue["kind"]] += issue.get("count", 1)
    # Report the main client's reply counters. A separate cache-only baseline has its own counters.
    usage = {key: value for key, value in vars(client.stats).items() if key == "calls" or key.endswith("_tokens") and key != "live_tokens"}
    save(out / "diagnostics.json", dict(note=TOOL_NOTE, counts=counts, failures=failures, requests=usage, midpoint_trials=midpoints))
    if picture_design:
        aliases.setdefault("format_choice", "chosen_by_value")
    if validity_only:
        summary = "| Input / tool | Trials | Midpoint fallbacks |\n| --- | --- | --- |\n"
        summary += "".join(f"| {key} | {len(trials)} | {n} |\n" for key, n in midpoints.items())
    else:
        if (heldout or fit_omission) and "quantity_code" in sizes:
            aliases.setdefault("quantity_code", None)
        count = len(trials) if heldout else sum(any(map(isfinite, row)) for row in means)
        summary = summary_table(scores, aliases, count, available=ratings if heldout or fit_omission else None)
        if picture_design:
            parts = []
            for line in summary.splitlines():
                name = line.split("|")[1].strip()
                if name.startswith("VLM alone"):
                    name = "frames/forced_choice"
                cell = {"Input / tool": "Midpoint fallbacks", "---": "---",
                        "constant": 0}.get(name, midpoints.get(name, "—"))
                parts.append(f"{line} {cell} |\n")
            summary = "".join(parts)
    if omitted:
        summary += "".join(f"\nOmitted {reason}\n" for reason in omitted)
    if heldout:
        log_scoring(client.model_id, task, "run_task", trials)
    save_text(out / "summary.md", summary)
    print(summary, end="")
    print(task, client.stats, dict(counts), f"{monotonic() - start:.1f}s wall time")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--scenes", choices=("reader", "truth"), default="reader")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--tool-pairs", help="Comma-separated +input:tool or -input:tool overrides")
    parser.add_argument("--send-baseline-requests", action="store_true")
    parser.add_argument("--designs", type=lambda value: value.split(","), help="Comma-separated design names")
    parser.add_argument("--trials", nargs="+", help="Only these development trial IDs (skips format fit comparisons)")
    parser.add_argument("--validity-only", action="store_true", help="Run only the named format trials and report coverage")
    parser.add_argument("--heldout", action="store_true", help="Score only the held-out split")
    args = parser.parse_args()
    try:
        split_options(args.task, args.heldout)
    except ValueError as error:
        parser.error(str(error))
    if args.heldout and (args.trials or args.validity_only):
        parser.error("Held-out confirmation requires the full split")
    if args.designs and set(args.designs) - DESIGNS.keys():
        parser.error("unknown design")
    from vlmbtom.config import load_settings
    settings = load_settings()
    folder = run_folder(args.task, args.scenes, settings.model, heldout=args.heldout)
    print(settings.banner(trial_folder(folder, args.trials)) + (" split=heldout" if args.heldout else ""), flush=True)
    # Regenerate the design-only score files alongside the combined comparison on replay.
    if not args.heldout and args.cache_only and args.designs is None and not args.tool_pairs and not args.trials:
        scoped = folder / "designs" / "format_choice"
        if (scoped / "summary.md").exists():
            run(args.task, args.scenes, True, designs=["format_choice"])
    run(args.task, args.scenes, args.cache_only, args.tool_pairs, args.send_baseline_requests, args.designs, args.trials, args.validity_only, args.heldout)


if __name__ == "__main__":
    main()
