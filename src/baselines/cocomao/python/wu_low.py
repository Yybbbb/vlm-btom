"""Run Wu1/Wu2 low B3/B4 and reuse the aligned B1/B2 control rows."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from getpass import getpass
import json
import math
import os
from pathlib import Path

from openai import OpenAI
from wu1_flash_aligned import BASE_URL, settings
from wu1_flash_batch import prompt, score

FIELDS = "trial_id baseline sample_id help_label score status missing_options".split()
MODES = ("B1", "B2", "B3", "B4")


def controls(exp):
    src = Path(f"wu{exp}_flash_aligned_medium_v1/scores_trials_1_to_24.csv")
    with src.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["baseline"] in ("B1", "B2")]
    keys = {(int(r["trial_id"]), r["baseline"], int(r["sample_id"])) for r in rows}
    expected = {(t, m, s) for t in range(1, 25) for m in MODES[:2] for s in range(1, 21)}
    if keys != expected or len(rows) != 960:
        raise ValueError(f"{src} 缺失或重复的 B1/B2 记录")
    for r in rows:
        label = ("A" if int(r["sample_id"]) % 2 else "B") if r["baseline"] == "B2" else ""
        if r["help_label"] != label or not 0 <= float(r["score"]) <= 100:
            raise ValueError(f"{src} 评分或标签异常")
    return rows


def frames(exp, trial):
    folder = Path(f"docs/experiment{exp}/intention/trials/{trial}")
    paths = sorted(folder.glob("*.png"), key=lambda p: int(p.stem))
    if not paths:
        raise ValueError(f"缺少图片 {folder}")
    return [{"type":"image_url","image_url":{"url":"data:image/png;base64," +
             base64.b64encode(p.read_bytes()).decode()}} for p in paths]


def one(client, out, trial, sample, mode, images):
    params = settings(mode)
    if params["extra_body"].get("thinking_budget") != 16000 or not params["extra_body"]["enable_thinking"] or "reasoning_effort" in params:
        raise ValueError("本地 medium 设置与对照不一致")
    params["extra_body"] = dict(params["extra_body"], thinking_budget=1024)
    label = ("A" if sample % 2 else "B") if mode == "B3" else ""
    question = prompt(label)
    stem = f"{trial:02}_{mode}_{sample:02}"
    for attempt in range(1, 4):
        path = out / f"{stem}_attempt{attempt}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["params"] != params or record["question"] != question:
                raise ValueError(f"缓存参数不匹配 {path}")
            response = record["response"]
        else:
            print(f"{out.name} 请求 {stem} 尝试 {attempt}", flush=True)
            result = client.chat.completions.create(messages=[{"role":"user","content":[
                *images, {"type":"text","text":question}]}], **params)
            response = result.model_dump(mode="json")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(params=params, question=question, response=response)))
            tmp.replace(path)
        try:
            choice = response["choices"][0]
            if not (choice["message"].get("content") or "").strip() or choice["finish_reason"] != "stop":
                raise ValueError("缺少完整回答")
            value, status, missing = score(response, mode, label)
            if not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("分数超出范围")
            return dict(zip(FIELDS, (trial, mode, sample, label, value, status, missing)))
        except ValueError as exc:
            if attempt == 3:
                raise ValueError(f"{path} 需复核：{exc}") from exc


def run(exp, client, workers, pilot):
    rows = controls(exp)
    out = Path(f"wu{exp}_flash_aligned_low_1024")
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if pilot:
            rows = []
        for t in range(1, 2 if pilot else 25):
            images = frames(exp, t)
            jobs = [pool.submit(one, client, out, t, n, m, images)
                    for n in range(1, 3 if pilot else 21) for m in MODES[2:]]
            try:
                rows.extend(job.result() for job in jobs)
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
            print(f"Wu{exp} 第 {t} 题 low B3/B4 已齐", flush=True)
        rows.sort(key=lambda r:(int(r["trial_id"]), r["baseline"], int(r["sample_id"])))
        if len(rows) != (4 if pilot else 1920):
            raise ValueError("行数异常")
        dest = out / ("pilot_low.csv" if pilot else "scores_trials_1_to_24.csv")
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, dest)
        print(f"已保存 {len(rows)} 条：{dest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=int, nargs="+", choices=(1,2), required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=2)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with OpenAI(base_url=BASE_URL, api_key=getpass("百炼北京区 API Key：").strip(),
                timeout=600, max_retries=2) as client:
        for exp in dict.fromkeys(args.experiment):
            run(exp, client, args.workers, args.pilot)
