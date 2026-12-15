"""VLM-alone baseline with Qwen4-Max thinking at the main model's effort (reasoning_effort "high", no budget), the
answers written on each question's scale.

The package's baseline (run_task, frames/forced_choice) reads option-letter probabilities from the first output token,
so it always runs with thinking off. Here the model thinks, then writes its answers. One request per trial shows
what participants saw:
- the participant instructions with their pictures, as the package's baseline shows them (instruction_header);
- every frame of the trial and the picture participants saw next to the questions, with the package's caption;
- the questions as participants saw them: a food-truck trial's own wording (it names the student), and for Wu the
  trial's displayed question and slider labels (Wu 2 names the players). Each item states its scale with the
  participants' end labels, and the middle label at the middle of the scale where participants saw one.
The model writes a whole number on every item's scale, in JSON. A reply that fails validation is asked again with
the reason (ATTEMPTS times at most), as component 5 does.

Each trial is asked RUNS times: run 0 as participants saw it, run 1 with every question group's options rotated by
one place (the package's option_orders) and seed 1; a task without question groups only changes the seed. Ratings
are the mean of the valid runs on the participants' scale; a distribution group (Baker belief) is then normalized
the way the human means are (each rating minus the scale minimum, divided by the group's sum).

Results go to outputs/models/qwen4-max-thinking/<task>/baseline_written/ (series frames/written_thinking), scored
with the package's own scoring (vlmbtom.evaluation.scoring.score). The connection (Qwen4-Max, thinking "high", usage
log) is set by scripts/qwen4max.py, which the entry script scripts/qwen4max_baseline.py imports first.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

from vlmbtom.commands import new_run_name, start_run
from vlmbtom.commands.run_task import TASKS, instruction_header
from vlmbtom.evaluation.scoring import score, summarize
from vlmbtom.readouts.inputs import stimulus
from vlmbtom.readouts.mental_states import CORRECTION
from vlmbtom.results import run_folder, save, save_text, trial_folder
from vlmbtom.config import OUTPUT_ROOT, ROOT
from vlmbtom.vlm.client import Picture, TransportFailure, VLMClient, join, ordered_map

from ..common import ANSWER, MAIN, NAMES, QUESTIONS, REFUSED, TASK_ORDER, check, layout, load, readable, say, \
    take_run, trial_questions

FOLDER = "baseline_written"
SERIES = "frames/written_thinking"
RUNS = 2
ATTEMPTS = 3
ANSWER_TOKENS = 1024  # the reply after thinking; the wrapper adds its thinking room
TASK_ATTEMPTS = 5
RETRY_DELAY_S = 300
LOGS = OUTPUT_ROOT / "logs"


def request(prefix, shown, text):
    return join(prefix, shown.parts, shown.caption + QUESTIONS.format(items=text) + ANSWER)


def ask(client, prompt, order, scales, seed, position):
    """Return the validated answers (None when every attempt fails) and the faults met. Each ask is at position plus
    its attempt. Transport failures and refusals propagate."""
    current, faults = prompt, []
    for attempt in range(1, ATTEMPTS + 1):
        try:
            reply = client.json(current, position=dict(position, attempt=attempt), seed=seed, max_tokens=ANSWER_TOKENS)
            return check(reply, order, scales), faults
        except (KeyError, TypeError, ValueError) as error:
            faults.append(str(error))
            current = join(prompt, CORRECTION.format(attempt=attempt, error=error))
    return None, faults


def combine(runs, queries, groups):
    """Return the trial's ratings: the mean of the valid runs, a distribution group then normalized like the human
    means (minus the scale minimum, divided by the group's sum)."""
    tags = [q["tag"] for q in queries]
    valid = [run for run in runs if run]
    if not valid:
        return dict.fromkeys(tags)
    mean = {tag: sum(run[tag] for run in valid) / len(valid) for tag in tags}
    minimum = {q["tag"]: q["min"] for q in queries}
    for group in groups:
        if group.get("kind", "distribution") == "distribution":
            shifted = {tag: mean[tag] - minimum[tag] for tag in group["tags"]}
            total = sum(shifted.values())
            for tag in group["tags"]:
                mean[tag] = shifted[tag] / total if total > 0 else None
    return mean


def prepare(task, trial_ids=None):
    config = TASKS[task]
    data = config.loader.load(task)
    if trial_ids is not None:
        wanted = set(map(str, trial_ids))
        data = {**data, "trials": [t for t in data["trials"] if str(t["id"]) in wanted]}
        if len(data["trials"]) != len(wanted):
            raise SystemExit(f"{task}: unknown trial IDs among {sorted(wanted)}")
    prefix = instruction_header(data, config.introduction, with_pictures=True)

    def build(trial, rotation):
        queries, groups = trial_questions(data, trial)
        text, order = layout(queries, groups, rotation)
        scales = {q["tag"]: (q["min"], q["max"]) for q in queries}
        return request(prefix, stimulus(trial, config.representation), text), order, scales, queries, groups

    return config, data, build


def show(tasks):
    for task in tasks or TASK_ORDER:
        _, data, build = prepare(task)
        trial = data["trials"][0]
        for rotation in range(RUNS):
            prompt, order, _, _, _ = build(trial, rotation)
            pictures = sum(isinstance(piece, Picture) for piece in prompt)
            print(f"===== {task} trial {trial['id']} run {rotation} ({pictures} pictures; items {order})")
            print(readable(prompt) if rotation == 0 else readable(prompt).split("Participants answered these")[1])
        print(f"{task}: {len(data['trials'])} trials x {RUNS} runs = {len(data['trials']) * RUNS} requests\n")


def run_one(task, trial_ids=None, run=None):
    """Run the baseline on one task as the run named run (a new name by default; an earlier run's name resumes it)."""
    config, data, build = prepare(task, trial_ids)
    trials = data["trials"]
    out = trial_folder(run_folder(task) / FOLDER, trial_ids)
    run = run or new_run_name()
    start_run(out, run)
    client = VLMClient(run=run)
    start = time.monotonic()

    def job(item):
        index, rotation = item
        prompt, order, scales, _, _ = build(trials[index], rotation)
        position = dict(stage="baseline/written", trial=str(trials[index]["id"]), run=rotation)
        try:
            answers, faults = ask(client, prompt, order, scales, seed=rotation, position=position)
            error = None if answers else f"no valid reply after {ATTEMPTS} attempts"
        except TransportFailure as failure:
            answers, faults, error = None, [], f"transport failure: {failure}"
        return dict(run=rotation, seed=rotation, items=order, answers=answers, faults=faults, error=error)

    jobs = [(index, rotation) for index in range(len(trials)) for rotation in range(RUNS)]
    results = ordered_map(client, job, jobs)
    records, rows, failures = [], [], []
    for index, trial in enumerate(trials):
        runs = results[index * RUNS:(index + 1) * RUNS]
        _, _, _, queries, groups = build(trial, 0)
        rating = combine([r["answers"] for r in runs], queries, groups)
        records.append(dict(id=trial["id"], runs=runs, rating=rating))
        rows.append({q["tag"]: rating[q["tag"]] for q in data["queries"]})
        for r in runs:
            if r["error"]:
                failures.append(dict(kind="invalid_answer" if r["error"].startswith("no valid") else "transport_failure",
                                     trial=trial["id"], run=r["run"], reason=r["error"], faults=r["faults"]))
            elif r["faults"]:
                failures.append(dict(kind="retried_answer", trial=trial["id"], run=r["run"], faults=r["faults"]))
    save(out / "records.json", records)
    save(out / "ratings.json", dict(note="Ratings on the participant response scale; a distribution group is "
                                         "normalized like the human means.", ids=[t["id"] for t in trials],
                                    ratings={SERIES: rows}))
    example = [f"## Run {rotation}\n\n```\n{readable(build(trials[0], rotation)[0])}\n```\n" for rotation in range(RUNS)]
    save_text(out / "prompt_example.md", f"# {task}: the requests for trial {trials[0]['id']}\n\n" + "\n".join(example))
    if trial_ids is None:
        score(out, data, config.loader.human(task), {SERIES: rows}, failures, [])
    usage = {k: v for k, v in vars(client.stats).items() if k == "calls" or k.endswith("_tokens") and k != "live_tokens"}
    save(out / "diagnostics.json", dict(failures=failures, requests=usage, live=client.stats.live_tokens))
    missing = sum(any(v is None for v in row.values()) for row in rows)
    print(f"{task}: {len(trials)} trials, {len(failures)} failure records, {missing} trials with a missing answer; "
          f"{client.stats}; {time.monotonic() - start:.0f}s", flush=True)


def run_all(script):
    """Run every task in turn through the entry script (a subprocess each), retried under the task's run name so a
    retry resumes it; then the report."""
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    batch = new_run_name()
    for task in TASK_ORDER:
        log = LOGS / f"qwen4max_baseline_{task}.log"
        run = f"{batch}-{task}"
        say(f"{task} start (run {run}, concurrency {env['VLM_CONCURRENCY']})")
        for attempt in range(1, TASK_ATTEMPTS + 1):
            begin = log.stat().st_size if log.exists() else 0
            with open(log, "a") as out:
                out.write(f"\n[{time.strftime('%m-%d %H:%M:%S')}] $ qwen4max_baseline.py task {task} --run {run}\n")
                out.flush()
                status = subprocess.run([sys.executable, str(script), "task", task, "--run", run], cwd=ROOT, env=env,
                                        stdout=out, stderr=subprocess.STDOUT).returncode
            if status == 0:
                say(f"{task} done")
                break
            with open(log) as written:
                written.seek(begin)
                output = written.read()
            if any(code in output for code in REFUSED):
                say(f"{task}: the service refused the key (see {log.name}); stopping")
                raise SystemExit(1)
            if attempt == TASK_ATTEMPTS:
                say(f"{task} failed {TASK_ATTEMPTS} times (see {log.name}); stopping")
                raise SystemExit(1)
            say(f"{task} failed (try {attempt} of {TASK_ATTEMPTS}); retrying in {RETRY_DELAY_S // 60} min")
            time.sleep(RETRY_DELAY_S)
    say("all tasks finished")
    report()


def report():
    """Compare the baseline with the main model (gamma = 1) on the same trials and bootstrap draws."""
    lines = ["# VLM 单独作答（Qwen4-Max 开思考 high，直接写分数）对比主模型\n\n",
             "配对差异为主模型减基线；试次重抽 10,000 次（种子 0），两行用同一批抽样。\n\n",
             "| 任务 | 基线 r | 主模型 r | Δr（主−基线） | 基线 MAE | 主模型 MAE | ΔMAE（主−基线） | 常数行 MAE | 缺答试次 |\n",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"]
    data = {}
    for task in TASK_ORDER:
        base = run_folder(task) / FOLDER
        ratings, refs = load(base / "ratings.json"), load(run_folder(task) / "mental_states" / "references.json")
        main = load(run_folder(task) / "mental_states" / "ratings.json")
        if not ratings or not refs or not main:
            lines.append(f"| {NAMES[task]} | 未完成 | | | | | | | |\n")
            continue
        tags, ids = refs["tags"], [str(i) for i in refs["ids"]]
        human = np.array([[np.nan if v is None else v for v in row] for row in refs["human"]], dtype=float)

        def matrix(id_list, rows):
            by_id = {str(i): row for i, row in zip(id_list, rows)}
            return np.array([[np.nan if by_id[i].get(t) is None else by_id[i][t] for t in tags] for i in ids],
                            dtype=float)

        b = matrix(ratings["ids"], ratings["ratings"][SERIES])
        m = matrix(main["ids"], main["ratings"][MAIN])
        scopes = [("desire", "欲望"), ("belief", "信念")] if task == "baker1" else [("pooled", "")]
        package = load(base / "metrics.json")
        for scope, label in scopes:
            cols = [k for k, t in enumerate(tags) if scope == "pooled" or t.startswith(scope)]
            result = summarize(human[:, cols], {"main": m[:, cols], "baseline": b[:, cols]}, [],
                               scope, [("main", "baseline")])
            constant = (package["groups"][scope] if task == "baker1" else package)["metrics"]["constant"]
            got, diff = result["metrics"], result["paired"]["main minus baseline"]
            d = 3 if scope == "belief" else 2 if task == "baker1" else 1
            fmt = lambda v, signed=False: (f"{v[0]:{'+' if signed else ''}.{d + (1 if signed else 0)}f} "
                                           f"[{v[1]:{'+' if signed else ''}.{d + (1 if signed else 0)}f}, "
                                           f"{v[2]:{'+' if signed else ''}.{d + (1 if signed else 0)}f}]")
            rfmt = lambda v, signed=False: (f"{v[0]:{'+' if signed else ''}.3f} [{v[1]:{'+' if signed else ''}.3f}, "
                                            f"{v[2]:{'+' if signed else ''}.3f}]")
            missing = int(np.isnan(b[:, cols]).any(axis=1).sum())
            name = f"{NAMES[task]} {label}".strip()
            lines.append(f"| {name} | {rfmt(got['baseline']['r'])} | {rfmt(got['main']['r'])} | {rfmt(diff['r'], True)} "
                         f"| {fmt(got['baseline']['mae'])} | {fmt(got['main']['mae'])} | {fmt(diff['mae'], True)} "
                         f"| {constant['mae'][0]:.{d}f} | {missing} |\n")
            data[f"{task}/{scope}"] = dict(baseline=got["baseline"], main=got["main"], constant=constant,
                                           main_minus_baseline=diff, missing=missing)
    usage = [json.loads(line) for line in (run_folder("aboody1").parent / "usage.jsonl").read_text().splitlines()]
    mine = [u for u in usage if any("qwen4max_baseline" in str(a) for a in u["argv"][:1])]
    total = {k: sum(u.get(k, 0) for u in mine) for k in ("requests", "prompt_tokens", "cached_tokens",
                                                         "completion_tokens", "reasoning_tokens", "seconds")}
    lines.append(f"\n用量（本基线实际发出的请求）：{total['requests']} 个请求，输入 {total['prompt_tokens'] / 1e6:.2f}M"
                 f"（缓存命中 {total['cached_tokens'] / 1e6:.2f}M），输出 {total['completion_tokens'] / 1e6:.2f}M"
                 f"（思考 {total['reasoning_tokens'] / 1e6:.2f}M）。\n")
    folder = run_folder("aboody1").parent / "comparison"
    save_text(folder / "baseline_written.md", "".join(lines))
    save(folder / "baseline_written.json", dict(scores=data, usage=total))
    print("".join(lines), end="")


def main(args, script, usage):
    """Run the command in args (show, task, run, report); script is the entry script, usage its help text."""
    if args[:1] == ["show"]:
        show(args[1:])
    elif args[:1] == ["task"] and len(args) >= 2 and args[1] in TASK_ORDER:
        rest, run = take_run(args[2:])
        ids = rest[rest.index("--trials") + 1:] if "--trials" in rest else None
        run_one(args[1], ids, run)
    elif args == ["run"]:
        run_all(script)
    elif args == ["report"]:
        report()
    else:
        raise SystemExit(usage)
