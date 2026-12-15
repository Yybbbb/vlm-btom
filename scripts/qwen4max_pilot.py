"""Pilot of Qwen4-Max (scripts/qwen4max.py) on three trials of each experiment, compared with the qwen3.8-flash
thinking run on the same trials.

The trials are, for each task, the flash thinking run's best, median and worst trial by mean absolute error against
the human means, each question divided by its response range (100; Baker desire 6, belief 1); chosen 2026-12-04.

Usage (from the repository root):
    python3 scripts/qwen4max_pilot.py run      # check the connection, run the five tasks side by side, then report
    python3 scripts/qwen4max_pilot.py report   # write the report from whatever has finished
Logs go to outputs/logs/qwen4max_pilot_<task>.log; the report to outputs/models/qwen4-max-thinking/pilot.md.
PILOT_CONCURRENCY (default 4) is each task's number of simultaneous requests.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vlmbtom.results import trial_folder  # noqa: E402

WRAPPER = REPO / "scripts" / "qwen4max.py"
MODELS = REPO / "outputs" / "models"
FLASH = MODELS / "qwen3.8-flash-thinking"
QWEN4 = MODELS / "qwen4-max-thinking"
LOGS = REPO / "outputs" / "logs"
REPORT = QWEN4 / "pilot.md"
TRIALS = {  # flash best, median, worst
    "aboody1": ["trial_37", "trial_11", "trial_38"],
    "aboody2": ["trial_36_1_1X", "trial_24_20_0X", "trial_24_40_1X"],
    "wu1": ["12", "1", "2"],
    "wu2": ["22", "18", "16"],
    "baker1": ["scenario-64", "scenario-02", "scenario-77"],
}
NAMES = {"aboody1": "Aboody 寻蛋", "aboody2": "Aboody 海盗", "wu1": "Wu 1", "wu2": "Wu 2", "baker1": "Baker 餐车"}
RANGE = {"desire": 6.0, "belief": 1.0}
ATTEMPTS = 3
RETRY_DELAY_S = 60
# check_api checks the pipeline cannot do without; "options" (letter probabilities) only serves the baseline.
NEEDED_CHECKS = ("text", "pictures", "json", "thinking")


def scale(tag):
    return RANGE.get(tag.split("_")[0], 100.0)


def digits(tag):
    return {"desire": 2, "belief": 3}.get(tag.split("_")[0], 1)


def wrapper(*args, log, concurrency=None):
    """Run scripts/qwen4max.py with args, output appended to log. Return the exit status."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if concurrency:
        env["VLM_CONCURRENCY"] = str(concurrency)
    with open(log, "a") as out:
        out.write(f"\n[{time.strftime('%H:%M:%S')}] $ qwen4max.py {' '.join(args)}\n")
        out.flush()
        return subprocess.run([sys.executable, str(WRAPPER), *args], cwd=REPO, stdout=out, stderr=subprocess.STDOUT).returncode


def run_one(task):
    """Read the task's pilot trials, then infer their mental states; each step tried up to ATTEMPTS times."""
    log = LOGS / f"qwen4max_pilot_{task}.log"
    concurrency = int(os.environ.get("PILOT_CONCURRENCY", 4))
    batch = os.environ.get("RUN") or f"qwen4max-pilot-{time.strftime('%Y-%m-%d-%H%M%S')}"
    # a retry resumes its step's run, so the reply cache answers what the failed try finished
    steps = [("run_task", task, "--skip-baseline", "--run", f"{batch}-{task}-readings", "--trials", *TRIALS[task]),
             ("infer_mental_states", task, "--run", f"{batch}-{task}-inference", "--trials", *TRIALS[task])]
    for step in steps:
        for attempt in range(1, ATTEMPTS + 1):
            if wrapper(*step, log=log, concurrency=concurrency) == 0:
                break
            if attempt == ATTEMPTS:
                return f"{task}: {step[0]} failed {ATTEMPTS} times (see {log.relative_to(REPO)})"
            time.sleep(RETRY_DELAY_S)
    return f"{task}: done"


def run():
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / "qwen4max_pilot_check.log"
    wrapper("check_api", log=log)
    lines = log.read_text().splitlines()
    failed = [name for name in NEEDED_CHECKS if any(line.startswith(f"FAILED {name}:") for line in lines)]
    passed = [name for name in NEEDED_CHECKS if any(line.startswith(f"ok     {name}:") for line in lines)]
    if failed or len(passed) < len(NEEDED_CHECKS):
        raise SystemExit(f"Connection check failed ({', '.join(failed) or 'no result'}); see {log.relative_to(REPO)}")
    print(f"[{time.strftime('%H:%M:%S')}] connection ok; running {', '.join(TRIALS)}", flush=True)
    with ThreadPoolExecutor(len(TRIALS)) as pool:
        for message in pool.map(run_one, TRIALS):
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
    report()


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def mean_error(rows):
    return statistics.mean(abs(value - human) / scale(tag) for tag, human, value in rows)


def usage_lines(task):
    """Return {command: summed usage} for this task's pilot commands in usage.jsonl."""
    totals = {}
    for line in (QWEN4 / "usage.jsonl").read_text().splitlines() if (QWEN4 / "usage.jsonl").exists() else []:
        entry = json.loads(line)
        argv = [str(a) for a in entry["argv"]]
        if task not in argv or not set(TRIALS[task]) <= set(argv):
            continue
        command = argv[0].rsplit(".", 1)[-1]  # argv[0] is the module name, vlmbtom.commands.<command>
        total = totals.setdefault(command, {})
        for name, value in entry.items():
            if isinstance(value, (int, float)) and name not in ("started", "ended"):
                total[name] = total.get(name, 0) + value
        total["wall"] = total.get("wall", 0) + entry["ended"] - entry["started"]
    return totals


def task_section(task):
    ids = TRIALS[task]
    flash = load(FLASH / task / "mental_states" / "ratings.json")
    refs = load(FLASH / task / "mental_states" / "references.json")
    human = {str(i): dict(zip(refs["tags"], row)) for i, row in zip(refs["ids"], refs["human"])}
    flash_by_id = {str(i): row for i, row in zip(flash["ids"], flash["ratings"][flash["main"]])}
    folder = trial_folder(QWEN4 / task / "mental_states", ids)
    qwen4 = load(folder / "ratings.json")
    text = [f"### {NAMES[task]}\n"]
    if qwen4 is None:
        text.append("未完成。\n")
        return text, None
    qwen4_by_id = {str(i): row for i, row in zip(qwen4["ids"], qwen4["ratings"][qwen4["main"]])}
    text.append("| 试次（flash 排位） | 问题 | 真人 | flash | Qwen4-Max |\n| --- | --- | --- | --- | --- |\n")
    pairs_flash, pairs_qwen4 = [], []
    for rank, trial in zip(("最好", "居中", "最差"), ids):
        for tag in refs["tags"]:
            h, f, q = human[trial][tag], flash_by_id[trial][tag], qwen4_by_id[trial][tag]
            d = digits(tag)
            text.append(f"| {trial}（{rank}） | {tag} | {h:.{d}f} | {f:.{d}f} | {q:.{d}f} |\n")
            pairs_flash.append((tag, h, f))
            pairs_qwen4.append((tag, h, q))
    errors = (mean_error(pairs_flash), mean_error(pairs_qwen4))
    text.append(f"\n平均误差（按量程归一）：flash {errors[0]:.3f}，Qwen4-Max {errors[1]:.3f}。\n")
    # skipped_draws only says a bootstrap statistic is undefined on three trials, so it is not counted.
    reading = [f for f in (load(trial_folder(QWEN4 / task, ids) / "diagnostics.json") or {}).get("failures", [])
               if f.get("kind") != "skipped_draws"]
    inference = [f for f in load(folder / "diagnostics.json") or [] if f.get("kind") != "skipped_draws"]
    kinds = sorted({f.get("kind") for f in reading + inference})
    text.append(f"失败记录（不计三个试次算不出自助区间的 skipped_draws）：读图 {len(reading)} 条，推断 {len(inference)} 条"
                + (f"（{'、'.join(kinds)}）" if kinds else "") + "。\n")
    return text, errors


def usage_table():
    rows = ["| 任务 | 步骤 | 请求 | 输入 token（缓存命中） | 输出 token（其中思考） | 用时 |\n",
            "| --- | --- | --- | --- | --- | --- |\n"]
    for task in TRIALS:
        for command, total in usage_lines(task).items():
            step = {"run_task": "读图 ⓪①", "infer_mental_states": "推断 ④⑤⑥"}.get(command, command)
            rows.append(f"| {NAMES[task]} | {step} | {total['requests']:.0f} | {total['prompt_tokens'] / 1e6:.2f}M "
                        f"（{total['cached_tokens'] / 1e6:.2f}M） | {total['completion_tokens'] / 1e6:.2f}M "
                        f"（{total['reasoning_tokens'] / 1e6:.2f}M） | {total['wall'] / 60:.0f} 分钟 |\n")
    flash = ["\nflash 同一任务读图（run_task）每个试次的平均用量，供对照：\n\n"]
    for task in TRIALS:
        diag = load(FLASH / task / "diagnostics.json")
        n = len(load(FLASH / task / "mental_states" / "ratings.json")["ids"])
        r = diag["requests"]
        flash.append(f"- {NAMES[task]}：{r['calls'] / n:.0f} 个请求，输入 {r['prompt_tokens'] / n / 1e6:.2f}M，"
                     f"输出 {r['completion_tokens'] / n / 1e6:.2f}M（思考 {r['reasoning_tokens'] / n / 1e6:.2f}M）\n")
    return rows + flash


def report():
    text = ["# Qwen4-Max 试跑：每个实验 3 个试次\n\n",
            "Qwen4-Max 开思考，思考强度 high，不限思考预算；其余与 flash 开思考的主模型相同。flash 一列取自 flash "
            "开思考主模型的全量结果。每个实验的 3 个试次是 flash 误差最小、居中、最大的试次。\n\n## 预测\n\n"]
    for task in TRIALS:
        section, _ = task_section(task)
        text += section + ["\n"]
    text += ["## 用量（Qwen4-Max 实际发出的请求，三个试次合计）\n\n"] + usage_table()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("".join(text))
    print(f"report written to {REPORT.relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("run", "report"):
        raise SystemExit(__doc__)
    run() if sys.argv[1] == "run" else report()
