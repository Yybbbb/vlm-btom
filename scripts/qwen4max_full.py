"""Full run of the main model with Qwen4-Max (scripts/qwen4max.py) on the five tasks, as scripts/run_main_model.sh
does for qwen3.8-flash: run_task --skip-baseline, then infer_mental_states with the request-free ablations
fitted_gamma and no_behaviour_as_prior.

The tasks run one after another, so FULL_CONCURRENCY (default 4) is the number of requests in flight at any time.
A failed step is tried again under the step's run name
(<RUN>-<task>-readings, <RUN>-<task>-inference), so the reply cache answers the requests the failed try finished, up
to ATTEMPTS times, RETRY_DELAY_S apart; an authentication refusal (HTTP 401 or 403) stops the run. RUN names the
batch (default qwen4max-<date and time>); give an interrupted batch's RUN again to resume it.

Usage (from the repository root):  python3 scripts/qwen4max_full.py   (RUN=<name> to resume a batch)
Logs: outputs/logs/qwen4max_full.log and outputs/logs/qwen4max_full_<task>.log; results under
outputs/models/qwen4-max-thinking/<task>/.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts" / "qwen4max.py"
LOGS = REPO / "outputs" / "logs"
TASKS = ("aboody1", "aboody2", "wu1", "wu2", "baker1")
ATTEMPTS = 5
RETRY_DELAY_S = 300
NEEDED_CHECKS = ("text", "pictures", "json", "thinking")
REFUSED = ("HTTP 401", "HTTP 403")


def say(message):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {message}", flush=True)


def wrapper(*args, log):
    """Run scripts/qwen4max.py with args, output appended to log. Return (exit status, the output it wrote)."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", VLM_CONCURRENCY=os.environ.get("FULL_CONCURRENCY", "4"))
    start = log.stat().st_size if log.exists() else 0
    with open(log, "a") as out:
        out.write(f"\n[{time.strftime('%m-%d %H:%M:%S')}] $ qwen4max.py {' '.join(args)}\n")
        out.flush()
        status = subprocess.run([sys.executable, str(WRAPPER), *args], cwd=REPO, stdout=out,
                                stderr=subprocess.STDOUT).returncode
    with open(log) as written:
        written.seek(start)
        return status, written.read()


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    status, output = wrapper("check_api", log=LOGS / "qwen4max_full_check.log")
    failed = [name for name in NEEDED_CHECKS if f"ok     {name}:" not in output]
    if failed:
        raise SystemExit(f"Connection check failed ({', '.join(failed)}); see outputs/logs/qwen4max_full_check.log")
    batch = os.environ.get("RUN") or f"qwen4max-{time.strftime('%Y-%m-%d-%H%M%S')}"
    say(f"connection ok; batch {batch} (to resume it, run again with RUN={batch}); "
        f"concurrency {os.environ.get('FULL_CONCURRENCY', '4')}; tasks {', '.join(TASKS)}")
    for task in TASKS:
        log = LOGS / f"qwen4max_full_{task}.log"
        for step in (("run_task", task, "--skip-baseline", "--run", f"{batch}-{task}-readings"),
                     ("infer_mental_states", task, "--ablations", "fitted_gamma", "no_behaviour_as_prior",
                      "--run", f"{batch}-{task}-inference")):
            say(f"{task} {step[0]} start")
            for attempt in range(1, ATTEMPTS + 1):
                status, output = wrapper(*step, log=log)
                if status == 0:
                    say(f"{task} {step[0]} done")
                    break
                if any(code in output for code in REFUSED):
                    say(f"{task} {step[0]}: the service refused the key (see {log.name}); stopping")
                    raise SystemExit(1)
                if attempt == ATTEMPTS:
                    say(f"{task} {step[0]} failed {ATTEMPTS} times (see {log.name}); stopping")
                    raise SystemExit(1)
                say(f"{task} {step[0]} failed (try {attempt} of {ATTEMPTS}); retrying in {RETRY_DELAY_S // 60} min")
                time.sleep(RETRY_DELAY_S)
    say("all tasks finished")


if __name__ == "__main__":
    main()
