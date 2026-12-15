"""Run beside wu1_flash_batch.py from the root of the Wu stimulus repository."""
import argparse
import base64
import csv
import fcntl
import json
import math
from getpass import getpass
from pathlib import Path

from openai import OpenAI
from wu1_flash_batch import prompt, score

MODEL = "qwen3.8-flash"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
OUTPUT = Path("wu1_flash_aligned_medium_v1")
MODES = ("B1", "B2", "B3", "B4")


def settings(mode):
    thinking = mode in ("B3", "B4")
    extra = dict(enable_thinking=thinking, top_k=20, min_p=0, repetition_penalty=1.0)
    if thinking:
        extra["thinking_budget"] = 16000
    params = dict(model=MODEL, temperature=1.0 if thinking else 0.7,
                  top_p=0.95 if thinking else 0.8,
                  presence_penalty=0 if thinking else 1.5, extra_body=extra,
                  max_tokens=18432 if thinking else (8 if mode == "B2" else 2048))
    if mode in ("B2", "B3"):
        params.update(logprobs=True, top_logprobs=5)
    return params


def run(last, samples, workers):
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    client = OpenAI(api_key=getpass('粘贴百炼北京区 API Key：').strip(), base_url=BASE_URL, timeout=600, max_retries=0)
    rows = []
    for trial in range(1, last + 1):
        folder = Path("docs/experiment1/intention/trials") / str(trial)
        paths = sorted(folder.glob("*.png"), key=lambda path: int(path.stem))
        if not paths:
            raise SystemExit(f"找不到图片：{folder}。请从 Wu 仓库根目录运行。")
        frames = []
        for path in paths:
            data = base64.b64encode(path.read_bytes()).decode()
            frames.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
        def one(sample, mode):
            label = ("A" if sample % 2 else "B") if mode in ("B2", "B3") else ""
            params = settings(mode)
            question = prompt(label)
            for attempt in range(3):
                suffix = f".retry{attempt}" if attempt else ""
                path = OUTPUT / f"{trial:02}_{mode}_{sample:02}{suffix}.json"
                if path.exists():
                    record = json.loads(path.read_text())
                    if record["params"] != params or record["question"] != question:
                        raise SystemExit(f"{path} 的设置与当前请求不同，已停止。")
                    result = record["response"]
                else:
                    print(f"请求第 {trial} 题 {mode} 第 {sample}/20 次", flush=True)
                    content = [*frames, {"type": "text", "text": question}]
                    response = client.chat.completions.create(
                        messages=[{"role": "user", "content": content}], **params)
                    result = json.loads(response.model_dump_json())
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(dict(params=params, question=question, response=result)))
                    tmp.replace(path)
                if mode not in ("B1", "B4"):
                    break
                try:
                    score(result, mode, label)
                except ValueError as exc:
                    if str(exc) != "最终数值需核查":
                        raise
                    if attempt < 2:
                        print(f"{path.name} 未取得有效分数，保留原回答，补采同一次。", flush=True)
                        continue
                break
            try:
                value, status, missing = score(result, mode, label)
                if not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError("分数超出量表")
            except ValueError as exc:
                raise SystemExit(f"{path} 需核查：{exc}。原始返回已保存。") from exc
            return (trial, mode, sample, label, value, status, missing)

        jobs = [(sample, mode) for sample in range(1, samples + 1) for mode in MODES]
        remaining = iter(enumerate(jobs))
        ordered = [None] * len(jobs)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            while True:
                while len(pending) < workers:
                    item = next(remaining, None)
                    if item is None:
                        break
                    index, (sample, mode) = item
                    pending[pool.submit(one, sample, mode)] = index
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    ordered[pending.pop(future)] = future.result()
        rows.extend(ordered)
    name = f"scores_trials_1_to_{last}.csv" if samples == 20 else "check_first_8.csv"
    table = OUTPUT / name
    tmp = table.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("trial_id", "baseline", "sample_id", "help_label", "score", "status", "missing_options"))
        writer.writerows(rows)
    tmp.replace(table)
    estimates = sum(row[5] == "estimated" for row in rows)
    print(f"已保存 {len(rows)} 条评分，其中 {estimates} 条为估计值：{table}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="第 1 题，四种基线各 2 次")
    group.add_argument("--through", type=int, choices=range(1, 25))
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("同一目录已有一个批次正在运行。")
        run(args.through or 1, 2 if args.check else 20, args.workers)
