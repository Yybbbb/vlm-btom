"""Running the settings: one setting on one task, the pilot and its estimate, the concurrency test, the full run, and
the command line behind scripts/flash_baseline.py."""
import json
import math
import os
import subprocess
import sys
import time

from vlmbtom.commands import new_run_name, start_run
from vlmbtom.commands.run_task import TASKS
from vlmbtom.config import ROOT, load_settings
from vlmbtom.evaluation.scoring import score
from vlmbtom.results import save, save_text
from vlmbtom.vlm.client import LETTER_ONLY, Picture, VLMClient, join

from ..common import REFUSED, TASK_ORDER, readable, say, take_run, trial_questions
from .logits import ORDERS, read_letters, run_logits
from .questions import LETTER_ENDING, binary_items, letter_request, pilot_ids, prepare, shown_for, written_request
from .report import report
from .settings import CELLS, LOGS, RESULTS, USAGE, cost
from .written import RUNS, run_written

TASK_ATTEMPTS = 5
RETRY_DELAY_S = 120


# ---- one setting on one task ---------------------------------------------------------------------------------------
def client_for(cell, run, cache=None):
    settings = load_settings()._replace(thinking=cell.thinking)
    if cache:
        settings = settings._replace(cache_path=cache)
    return VLMClient(settings=settings, run=run)


def out_folder(cell, task, kind):
    if kind == "bench":
        return RESULTS / "bench" / f"c{os.environ['VLM_CONCURRENCY']}" / cell.name / task
    return RESULTS / ("pilot" if kind == "pilot" else "") / cell.name / task


def usage_of(client):
    stats = client.stats
    every = {k: getattr(stats, k) for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens",
                                             "image_tokens")}
    live = {k: stats.live_tokens.get(k, 0) for k in every}
    return dict(requests=stats.calls, live_requests=stats.calls - stats.cache_hits, every=every, live=live,
                http_seconds=round(stats.seconds, 1), rate_limit_retries=stats.rate_limit_retries)


def run_one(cell_name, task, trial_ids=None, kind=None, run=None):
    """Run one setting on one task (kind "full", or "pilot" / "bench" on trial_ids) as the run named run (a new name
    by default; an earlier run's name resumes it); return the number of trials with a missing answer."""
    kind = kind or ("pilot" if trial_ids is not None else "full")
    cell = CELLS[cell_name]
    config, data, prefix = prepare(task, trial_ids)
    out = out_folder(cell, task, kind)
    run = run or new_run_name()
    start_run(out, run)
    client = client_for(cell, run)
    start = time.monotonic()
    if cell.written:
        records, rows, failures, example = run_written(client, config, data, prefix)
    else:
        records, rows, failures, example = run_logits(client, config, data, prefix, cell.thinking)
    trials = data["trials"]
    series = f"frames/{cell.name}"
    save(out / "records.json", records)
    save(out / "ratings.json", dict(note="Ratings on the participant response scale; a distribution group is "
                                         "normalized like the human means.", ids=[t["id"] for t in trials],
                                    ratings={series: rows}))
    save_text(out / "prompt_example.md", f"# {cell.label}, {task}: the requests for trial {trials[0]['id']}\n\n"
              + "\n".join(example))
    missing = sum(any(v is None for v in row.values()) for row in rows)
    if trial_ids is None and not missing:
        score(out, data, config.loader.human(task), {series: rows}, failures, [])
    usage = usage_of(client)
    wall = time.monotonic() - start
    kinds = {}
    for failure in failures:
        kinds[failure["kind"]] = kinds.get(failure["kind"], 0) + 1
    save(out / "diagnostics.json", dict(counts=kinds, failures=failures, usage=usage, wall_seconds=round(wall, 1),
                                        trials_with_missing_answers=missing))
    USAGE.parent.mkdir(parents=True, exist_ok=True)
    with open(USAGE, "a") as ledger:
        ledger.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), cell=cell.name, task=task,
                                     trials=len(trials), subset=trial_ids is not None, kind=kind,
                                     concurrency=int(os.environ["VLM_CONCURRENCY"]), wall_seconds=round(wall, 1),
                                     **usage)) + "\n")
    print(f"{cell.label} {task}: {len(trials)} trials, {missing} with a missing answer, {kinds}; "
          f"{usage['live_requests']} new requests of {usage['requests']}, live cost ≈ ¥{cost(usage['live']):.2f}; "
          f"{wall:.0f}s", flush=True)
    return missing


# ---- modes ---------------------------------------------------------------------------------------------------------
def requests_per_trial(cell, data, trial):
    queries, groups = trial_questions(data, trial)
    if cell.written:
        return RUNS
    return len(binary_items(queries, groups)) * ORDERS * (2 if cell.thinking else 1)


def show(tasks):
    for task in tasks or TASK_ORDER:
        config, data, prefix = prepare(task)
        trial = data["trials"][0]
        shown = shown_for(config, trial)
        queries, groups = trial_questions(data, trial)
        prompt, order = written_request(prefix, shown, queries, groups, 0)
        pictures = sum(isinstance(piece, Picture) for piece in prompt)
        print(f"===== {task} trial {trial['id']} ({pictures} pictures)\n--- written, run 0 (items {order})")
        print(readable(prompt))
        for tag, question, high, low, _ in binary_items(queries, groups):
            text = readable(letter_request(prefix, shown, question, [high, low]))
            print(f"--- logits, {tag}, high end as A (system: {LETTER_ONLY!r}) ...\n" + text.split(shown.caption)[-1])
        counts = {name: sum(requests_per_trial(cell, data, t) for t in data["trials"]) for name, cell in CELLS.items()}
        print(f"{task}: {len(data['trials'])} trials; requests {counts}\n")


def check_live(check_cache):
    """A few tiny live requests: plain text, letters in both orders without and with thinking, JSON with thinking.
    Their replies are cached in check_cache, apart from the runs' cache."""
    from PIL import Image
    picture = check_cache.with_name(check_cache.stem + "_blue.png")
    picture.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (256, 256), (30, 60, 220)).save(picture)
    failed = []

    def result(name, ok, detail):
        print(f"{'ok    ' if ok else 'FAILED'} {name}: {detail}", flush=True)
        if not ok:
            failed.append(name)

    run = f"check-{new_run_name()}"
    plain = client_for(CELLS["written_nothink"], run, check_cache)
    reply = plain.text("What is two plus two? Reply with the number only.", position=dict(stage="check/text"),
                       max_tokens=8)
    result("text", "4" in reply, repr(reply))
    for cell in (CELLS["logits_nothink"], CELLS["logits_think"]):
        client = client_for(cell, run, check_cache)
        probabilities = []
        for options in (["Blue", "Red"], ["Red", "Blue"]):
            prompt = join(Picture(picture, "Frame 0"), "\n\nWhat colour is the picture labelled Frame 0?"
                          + LETTER_ENDING.format(listing=f"A. {options[0]}\nB. {options[1]}"))
            position = dict(stage="check/letters", cell=cell.name, options="/".join(options))
            weights, record = read_letters(client, prompt, cell.thinking, position)
            probabilities.append(weights[options.index("Blue")] / sum(weights))
        result(cell.name, min(probabilities) > 0.9, f"P(blue) {probabilities[0]:.4f} / {probabilities[1]:.4f}; {record}")
    thinking = client_for(CELLS["written_think"], run, check_cache)
    reply = thinking.json('Return the JSON object {"answer": n} where n is two plus two.',
                          position=dict(stage="check/json"), max_tokens=64)
    result("json with thinking", reply.get("answer") == 4, f"{reply}; {thinking.stats.reasoning_tokens} reasoning tokens")
    print("all checks ok" if not failed else "FAILED: " + ", ".join(failed), flush=True)
    return 1 if failed else 0


def subprocess_step(script, args, log):
    """Run the entry script with args, output appended to log; return (status, output)."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    begin = log.stat().st_size if log.exists() else 0
    with open(log, "a") as out:
        out.write(f"\n[{time.strftime('%m-%d %H:%M:%S')}] $ {script.name} {' '.join(args)}\n")
        out.flush()
        status = subprocess.run([sys.executable, str(script), *args], cwd=ROOT, env=env, stdout=out,
                                stderr=subprocess.STDOUT).returncode
    with open(log) as written:
        written.seek(begin)
        return status, written.read()


def run_steps(script, steps):
    """Run (cell, task, extra args) steps in turn, each retried TASK_ATTEMPTS times under one run name, so a retry
    resumes the step (the reply cache answers what the failed try finished); stop on a refused key."""
    LOGS.mkdir(parents=True, exist_ok=True)
    batch = new_run_name()
    for cell, task, extra in steps:
        log = LOGS / f"{cell}_{task}{'_pilot' if extra else ''}.log"
        run = f"{batch}-{cell}-{task}{'-pilot' if extra else ''}"
        say(f"{CELLS[cell].label} {task}{' (pilot)' if extra else ''} start (run {run}, concurrency "
            f"{os.environ['VLM_CONCURRENCY']})")
        for attempt in range(1, TASK_ATTEMPTS + 1):
            status, output = subprocess_step(script, ["task", cell, task, "--run", run, *extra], log)
            if status == 0:
                say(f"{CELLS[cell].label} {task} done: {output.strip().splitlines()[-1] if output.strip() else ''}")
                break
            if any(code in output for code in REFUSED):
                say(f"{task}: the service refused the key (see {log}); stopping")
                raise SystemExit(1)
            if attempt == TASK_ATTEMPTS:
                say(f"{CELLS[cell].label} {task} failed {TASK_ATTEMPTS} times (see {log}); stopping")
                raise SystemExit(1)
            say(f"{CELLS[cell].label} {task} failed (try {attempt} of {TASK_ATTEMPTS}); retrying in {RETRY_DELAY_S}s")
            time.sleep(RETRY_DELAY_S)


def pilot(script):
    steps = [(cell, task, ["--trials", *pilot_ids(task)]) for cell in CELLS for task in TASK_ORDER]
    run_steps(script, steps)
    estimate()


def estimate():
    """Extrapolate the full run from the pilot's usage: tokens per trial times the task's trials, at the pilot's cache
    share; time from the pilot's seconds per request at the configured concurrency."""
    rows = [json.loads(line) for line in USAGE.read_text().splitlines()] if USAGE.exists() else []
    latest = {}
    for row in rows:
        if row.get("kind", "pilot" if row["subset"] else "full") == "pilot":
            latest[(row["cell"], row["task"])] = row
    concurrency = int(os.environ["VLM_CONCURRENCY"])
    lines = ["| 设置 | 任务 | 请求 | 输入 M（缓存） | 输出 M（思考） | 费用 ¥ | 时长 min |", "| --- | --- | --- | --- | --- | --- | --- |"]
    total_cost = total_minutes = 0
    for name, cell in CELLS.items():
        for task in TASK_ORDER:
            row = latest.get((name, task))
            if not row:
                continue
            data = TASKS[task].loader.load(task)
            scale = len(data["trials"]) / row["trials"]
            requests = sum(requests_per_trial(cell, data, t) for t in data["trials"])
            tokens = {k: v * scale for k, v in row["every"].items()}
            money = cost(tokens)
            per_request = row["http_seconds"] / row["live_requests"] if row["live_requests"] else float("nan")
            minutes = requests * per_request / concurrency / 60
            total_cost += money
            total_minutes += minutes if math.isfinite(minutes) else 0
            lines.append(f"| {cell.label} | {task} | {requests} | {tokens['prompt_tokens'] / 1e6:.1f}"
                         f"（{tokens['cached_tokens'] / 1e6:.1f}） | {tokens['completion_tokens'] / 1e6:.2f}"
                         f"（{tokens['reasoning_tokens'] / 1e6:.2f}） | {money:.1f} | {minutes:.0f} |")
    pilot_cost = sum(cost(row["live"]) for row in rows if row.get("kind", "pilot" if row["subset"] else "full") == "pilot")
    lines.append(f"\n全量外推：约 ¥{total_cost:.0f}，并发 {concurrency} 下约 {total_minutes / 60:.1f} 小时"
                 f"（试跑已花 ¥{pilot_cost:.2f}；全量是另一个 run，试跑的试次会重新请求）。")
    text = "\n".join(lines) + "\n"
    save_text(RESULTS / "pilot" / "estimate.md", "# 按试跑外推的全量用量\n\n" + text)
    print(text, end="")


BENCH_TASK = "baker1"
BENCH_CELLS = ("logits_nothink", "logits_think")
BENCH_LEVELS = (32, 64)
BENCH_TRIALS = 12  # per level: 12 trials x 12 reads = 144 jobs, more than twice the highest level


def bench_ids():
    """Baker trials for each concurrency level, apart from the pilot's and from each other (a cached reply would
    return at once and say nothing about the service)."""
    pilot_trials = set(pilot_ids(BENCH_TASK))
    free = [str(t["id"]) for t in TASKS[BENCH_TASK].loader.load(BENCH_TASK)["trials"] if str(t["id"]) not in pilot_trials]
    return [free[k * BENCH_TRIALS:(k + 1) * BENCH_TRIALS] for k in range(len(BENCH_LEVELS))]


def bench(script):
    """Run the Baker logits settings on fresh trials at each level of BENCH_LEVELS, once each (each its own run), and
    tabulate throughput, latency and rate-limit retries."""
    LOGS.mkdir(parents=True, exist_ok=True)
    statuses = {}
    batch = new_run_name()
    for level, ids in zip(BENCH_LEVELS, bench_ids()):
        for cell in BENCH_CELLS:
            log = LOGS / f"bench_c{level}_{cell}.log"
            say(f"concurrency {level}: {CELLS[cell].label} {BENCH_TASK}, {len(ids)} trials")
            os.environ["FLASH_CONCURRENCY"] = str(level)
            status, output = subprocess_step(script, ["task", cell, BENCH_TASK, "--bench", "--run",
                                                      f"{batch}-bench-c{level}-{cell}", "--trials", *ids], log)
            statuses[(level, cell)] = status
            last = output.strip().splitlines()[-1] if output.strip() else ""
            say(f"concurrency {level}: {CELLS[cell].label} {'done' if status == 0 else f'FAILED (exit {status})'}: {last[:300]}")
            if any(code in output for code in REFUSED):
                say("the service refused the key; stopping")
                raise SystemExit(1)
    bench_table(statuses)


def bench_table(statuses=None):
    rows = [json.loads(line) for line in USAGE.read_text().splitlines()] if USAGE.exists() else []
    picked = {}
    for row in rows:
        kind = row.get("kind")
        if row["task"] == BENCH_TASK and row["cell"] in BENCH_CELLS and kind in ("pilot", "bench"):
            picked[(kind, row.get("concurrency"), row["cell"])] = row
    lines = ["| 并发 | 设置 | 试次 | 实发请求 | 墙钟 s | 请求/分钟 | 输入 M token/分钟 | 每请求 HTTP 秒 | 429 重试 | 退出 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (kind, level, cell), row in sorted(picked.items(), key=lambda item: (item[0][1] or 0, item[0][2])):
        minutes = row["wall_seconds"] / 60
        live = row["live_requests"]
        lines.append(f"| {level}{'（试跑）' if kind == 'pilot' else ''} | {CELLS[cell].label} | {row['trials']} | {live} "
                     f"| {row['wall_seconds']:.0f} | {live / minutes:.0f} | {row['live']['prompt_tokens'] / 1e6 / minutes:.1f} "
                     f"| {row['http_seconds'] / live if live else float('nan'):.1f} | {row['rate_limit_retries']} "
                     f"| {(statuses or {}).get((level, cell), 0) if kind == 'bench' else 0} |")
    failed = [f"{level} {cell}" for (level, cell), status in (statuses or {}).items() if status]
    if failed:
        lines.append(f"\n失败（无记录行，见 {LOGS.relative_to(ROOT)}/bench_*.log）：{', '.join(failed)}")
    text = "\n".join(lines) + "\n"
    save_text(RESULTS / "bench" / "bench.md", "# 并发测试（Baker，logits 两种设置）\n\n" + text)
    print(text, end="")


def run_all(script, cells):
    unknown = [c for c in cells if c not in CELLS]
    if unknown:
        raise SystemExit(f"unknown settings {unknown}; choose from {list(CELLS)}")
    run_steps(script, [(cell, task, []) for cell in cells or CELLS for task in TASK_ORDER])
    say("all settings finished")
    report()


def main(args, script, check_cache, usage):
    """Run the command in args; script is the entry script (rerun for each step), check_cache the reply cache of the
    connection check, usage the help text."""
    if args[:1] == ["show"]:
        show(args[1:])
    elif args == ["check"]:
        raise SystemExit(check_live(check_cache))
    elif args == ["pilot"]:
        pilot(script)
    elif args == ["estimate"]:
        estimate()
    elif args[:1] == ["task"] and len(args) >= 3 and args[1] in CELLS and args[2] in TASK_ORDER:
        rest, run = take_run(args[3:])
        kind = "bench" if "--bench" in rest else None
        rest = [a for a in rest if a != "--bench"]
        ids = rest[rest.index("--trials") + 1:] if "--trials" in rest else None
        raise SystemExit(2 if run_one(args[1], args[2], ids, kind, run) else 0)
    elif args == ["bench"]:
        bench(script)
    elif args == ["bench-table"]:
        bench_table()
    elif args[:1] == ["run"]:
        run_all(script, args[1:])
    elif args == ["report"]:
        report()
    else:
        raise SystemExit(usage)
