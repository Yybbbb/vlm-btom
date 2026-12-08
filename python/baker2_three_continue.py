import argparse
import csv
import fcntl
import importlib
import inspect
import math
import os
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from getpass import getpass
from pathlib import Path

CONFIG = {
    "baker1": ("baker1_resume_s07_rolling", 73, 1, 7),
    "baker2": ("baker2_resume_s05_b1_19_rolling", 19, 0, 10),
}
MODES = ("B1", "B2", "B3", "B4")
HEADER = ("trial_id", "target", "baseline", "sample_id",
          "high_label", "score", "status", "missing_options")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=CONFIG)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error("--workers 需要在 1 到 64 之间")

    name, scenes, lower, upper = CONFIG[args.experiment]
    root = Path.home() / "Downloads/CogAI-final-project-main-model"
    os.chdir(root)
    runner = importlib.import_module(name)
    # 提前检查本机 rolling 版是否保留原函数接口
    inspect.signature(runner.sample_one).bind(root, None, None, None, None, None)
    out = root / "outputs" / f"{args.experiment}_flash_medium_formal"
    dest = out / f"scores_all_{scenes}_reps3.csv"
    planned = scenes * 6 * 4 * 3

    def jobs():
        seen = set()
        for index in range(scenes):
            trial, content, queries = runner.inputs(root, index)
            tags = [q["tag"] for q in queries]
            if trial in seen or len(tags) != 6 or len(set(tags)) != 6:
                raise ValueError(f"场景或评分目标异常：{trial} {tags}")
            seen.add(trial)
            for sample in (1, 2, 3):
                for q in queries:
                    for mode in MODES:
                        key = (trial, q["tag"], mode, sample)
                        yield key, (trial, content, (sample, q, mode))

    if not args.run:
        count = sum(1 for _ in jobs())
        print(f"本地检查通过：{scenes} 个场景，{count} 条计划评分。")
        print(f"正式结果将写入 {dest}")
        return

    from openai import OpenAI
    from wu1_flash_aligned import BASE_URL

    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{args.experiment} 的结果目录正被另一个进程使用。")

        rows = {}
        deferred = []
        stream = iter(jobs())
        pending = {}
        with OpenAI(base_url=BASE_URL, api_key=getpass("百炼北京区 API Key：").strip(),
                    timeout=600, max_retries=2) as client:
            with ThreadPoolExecutor(args.workers) as pool:
                try:
                    while True:
                        while len(pending) < args.workers:
                            job = next(stream, None)
                            if job is None:
                                break
                            key, (trial, content, spec) = job
                            future = pool.submit(runner.sample_one, root, out,
                                                 trial, content, client, spec)
                            pending[future] = key
                        if not pending:
                            break
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            key = pending.pop(future)
                            try:
                                row = future.result()
                            except SystemExit as exc:
                                if "需复核" not in str(exc):
                                    raise
                                print(f"暂存待复核 {key}，继续下一条", flush=True)
                                deferred.append(key)
                                continue
                            if (len(row) != len(HEADER) or tuple(row[:4]) != key
                                    or key in rows or not math.isfinite(float(row[5]))
                                    or not lower <= float(row[5]) <= upper):
                                raise ValueError(f"评分行异常：{key}")
                            rows[key] = row
                            if len(rows) % 72 == 0:
                                print(f"{args.experiment} 已核对 {len(rows)}/{planned} 条",
                                      flush=True)
                finally:
                    for future in pending:
                        future.cancel()

        if deferred:
            report = out / "pending_reps3.tsv"
            with report.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow(("trial_id", "target", "baseline", "sample_id"))
                writer.writerows(sorted(deferred))
            print(f"已通过 {len(rows)}/{planned} 条，待复核 {len(deferred)} 条：{report}")
        if len(rows) != planned:
            raise ValueError(f"应有 {planned} 条，实际 {len(rows)} 条")
        with tempfile.NamedTemporaryFile("w", dir=out, newline="", encoding="utf-8",
                                         delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            writer.writerows(rows[k] for k in sorted(rows))
        os.replace(f.name, dest)
        print(f"已完成 {len(rows)} 条评分：{dest}")


if __name__ == "__main__":
    main()
