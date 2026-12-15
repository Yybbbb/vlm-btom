"""Run the full Baker1 experiment with the aligned Wu settings."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import argparse
import io
import base64
import csv
import fcntl
import hashlib
import json
import math
import mimetypes
import os
from getpass import getpass
from pathlib import Path
import re
import tempfile


def image(path):
    mime = mimetypes.guess_type(path)[0]
    if not mime or not mime.startswith("image/"):
        raise ValueError(f"未知图片类型 {path}")
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{payload}"}}


def text(value):
    return {"type": "text", "text": value}


def inputs(root, index):
    data = json.loads((root / "outputs/tasks/baker1/data.json").read_text())
    meta = data["metadata"]
    trials = [r["trial"] for r in data["records"] if not r["trial"]["truth"]["analysis_excluded"]]
    if len(trials) != 73 or len({t["id"] for t in trials}) != 73 or trials[0]["id"] != "scenario-01":
        raise ValueError("场景清单与预期不符")
    trial = trials[index]
    qs = trial["queries"]
    expected = {"desire_korean", "desire_lebanese", "desire_mexican",
                "belief_lebanese", "belief_mexican", "belief_none"}
    if (len(qs) != 6 or {q["tag"] for q in qs} != expected
            or any((q["min"], q["max"]) != (1, 7) for q in qs)
            or not trial["images"] or len(trial["question_images"]) != 1):
        raise ValueError("题目、量表或图片与预期不符")
    content = []
    for part in re.split(r"(\{\{picture \d+\}\})", meta["instructions"]):
        marker = re.fullmatch(r"\{\{picture (\d+)\}\}", part)
        if marker:
            path = root / meta["instruction_images"][int(marker[1])]
            if path.suffix.lower() == ".gif":
                from PIL import Image, ImageSequence
                with Image.open(path) as animation:
                    for frame in ImageSequence.Iterator(animation):
                        buffer = io.BytesIO()
                        frame.convert("RGB").save(buffer, format="PNG")
                        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
                        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + payload}})
            else:
                content.append(image(path))
        elif part.strip():
            content.append(text(part.strip()))
    content.append(text("The following frames show the student’s route, in chronological order."))
    content.extend(image(root / path) for path in trial["images"])
    content.append(text("Response screen: the question mark identifies the location used in the belief questions."))
    content.extend(image(root / path) for path in trial["question_images"])
    return trials[index]["id"], content, qs


def final_option_view(result):
    choice = result["choices"][0]
    msg = choice["message"]
    raw = msg.get("content") or ""
    if raw.strip() in ("A", "B"):
        return result
    match = re.search(r"(?:^|\n)[ \t]*(?P<bold>\*\*)?(?P<letter>[AB])(?(bold)\*\*)\s*\Z", raw)
    if not match or choice.get("finish_reason") != "stop":
        raise ValueError("没有明确的末行选项")
    letter = match["letter"]
    first = re.fullmatch(r"(?:\*\*)?([AB])(?:\*\*)?", raw.strip().splitlines()[0].strip())
    if first and first[1] != letter:
        raise ValueError("首末选项冲突")
    tokens = list((choice.get("logprobs") or {}).get("content") or [])
    markers = [i for i, t in enumerate(tokens) if t["token"].strip() == "</think>"]
    head = tokens[markers[-1]:markers[-1]+1] if markers else []
    if markers:
        tokens = tokens[markers[-1]+1:]
    while tokens and tokens[-1]["token"] in ("<|im_end|>", "<|endoftext|>"):
        tokens.pop()
    pieces = [bytes(t["bytes"]) if t.get("bytes") is not None else t["token"].encode() for t in tokens]
    stream = b"".join(pieces).rstrip()
    visible = raw.encode().rstrip()
    if not stream.endswith(visible):
        raise ValueError("回答无法与 token 对齐")
    offset = len(stream) - len(visible) + len(raw[:match.start("letter")].encode())
    for token, piece in zip(tokens, pieces):
        if offset < len(piece):
            if piece.strip() == letter.encode() and token["token"].strip() == letter:
                return {**result, "choices": [{**choice, "message": {**msg, "content": letter},
                        "logprobs": {"content": head + [token]}}]}
            break
        offset -= len(piece)
    raise ValueError("末行选项未对应独立字母 token")


def direct_view(response, extended=False):
    choice = response["choices"][0]
    msg = choice["message"]
    lines = (msg.get("content") or "").strip().splitlines()
    if choice.get("finish_reason") != "stop" or not lines:
        raise ValueError("缺少正常结束的直接评分")
    line = lines[-1].strip()
    if extended:
        line = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", line)
        match = re.fullmatch(r"(?:(?:Answer|Rating|Score)\s*:\s*)?([1-7])\.?", line, re.I)
    else:
        match = re.fullmatch(r"(?:Answer\s*:\s*)?([1-7])", line, re.I)
    if not match:
        raise ValueError("末行没有明确的 1–7 分数")
    return {**response, "choices": [{**choice, "message": {**msg, "content": match[1]}}]}


SUPPLEMENT = {
    "scenario-19_belief_mexican_B2_01",
    "scenario-37_desire_mexican_B1_01",
    "scenario-65_desire_mexican_B2_02",
    "scenario-70_belief_mexican_B1_03",
}

# Only use the exact final declarations reviewed against the original responses.
REVIEWED = {
    "scenario-28_desire_lebanese_B1_03_attempt1.json": ("**Response:** 1", "1"),
    "scenario-42_desire_lebanese_B1_03_attempt1.json": ("Value: 7.", "7"),
    "scenario-65_desire_korean_B1_02_attempt1.json": ("**Final Answer:** 2", "2"),
    "scenario-66_desire_korean_B1_03_attempt1.json": ("I will provide the integer 6.", "6"),
    "scenario-77_belief_mexican_B1_01_attempt2.json": ("Response: 1", "1"),
}


def sample_one(root, out, trial, content, client, job):
    from wu1_flash_aligned import settings
    from wu1_flash_batch import score
    sample, q, mode = job
    label = ""
    question = (q["prompt"] + f"\nScale: 1 = {q['low_label']}; 4 = {q['mid_label']}; 7 = {q['high_label']}.")
    if mode in ("B2", "B3"):
        label = "A" if sample % 2 else "B"
        endpoints = [q["high_label"], q["low_label"]]
        if label == "B":
            endpoints.reverse()
        question += (f"\nWhich endpoint better answers the question above?"
                     f"\nA. {endpoints[0]}\nB. {endpoints[1]}\nAnswer with only A or B.")
    else:
        question += "\nReturn only one integer from 1 to 7."
    params = settings(mode)
    messages = [{"role": "user", "content": [*content, text(question)]}]
    fingerprint = hashlib.sha256(json.dumps([params, messages], sort_keys=True).encode()).hexdigest()
    stem = f"{trial}_{q['tag']}_{mode}_{sample:02}"
    review = []
    max_attempts = 6 if stem == "scenario-07_belief_none_B2_03" else 3
    if stem in SUPPLEMENT:
        max_attempts = 9
    for attempt in range(1, max_attempts + 1):
        path = out / f"{stem}_attempt{attempt}.json"
        if not path.exists() and trial == "scenario-01" and sample <= 2:
            pilot = root / "outputs/baker1_flash_medium_pilot" / path.name
            if pilot.is_file():
                path = pilot
        if path.exists():
            record = json.loads(path.read_text())
            if record["fingerprint"] != fingerprint:
                raise ValueError(f"缓存与当前输入不一致 {path}")
        else:
            if stem not in SUPPLEMENT or attempt <= 3:
                raise SystemExit(f"预期的已有缓存缺失：{path}")
            if client is None:
                raise SystemExit(f"本地缺少缓存：{path}")
            print(f"请求 {stem}（第 {attempt} 次尝试）", flush=True)
            response = client.chat.completions.create(messages=messages, **params)
            record = dict(fingerprint=fingerprint, params=params, question=question,
                          response=response.model_dump(mode="json"))
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(record, ensure_ascii=False))
            os.replace(temp, path)
        try:
            result = record["response"]
            choice = result["choices"][0]
            msg = choice["message"]
            raw = (msg.get("content") or "").strip()
            if path.name in REVIEWED:
                tail, value_text = REVIEWED[path.name]
                if choice["finish_reason"] != "stop" or not raw or raw.splitlines()[-1].strip() != tail:
                    raise RuntimeError(f"复核原文不匹配：{path}")
                result = {**result, "choices": [{**choice, "message": {**msg, "content": value_text}}]}
            if path.name == "scenario-65_belief_none_B2_03_attempt2.json":
                tokens = choice["logprobs"]["content"]
                if (choice["finish_reason"] != "stop" or raw != "B." or tokens[0]["token"] != "B"
                        or not {"A","B"}.issubset(t["token"] for t in tokens[0]["top_logprobs"])
                        or label != "A" or not question.endswith("A. Very likely\nB. Very unlikely\nAnswer with only A or B.")):
                    raise RuntimeError(f"复核选项不匹配：{path}")
                result = {**result, "choices": [{**choice, "message": {**msg, "content": "B"}}]}
            if stem in SUPPLEMENT and choice["finish_reason"] != "stop":
                raise ValueError("回答未正常结束")
            if stem in SUPPLEMENT and not label and choice["finish_reason"] == "stop":
                try:
                    result = direct_view(result, extended=True)
                except ValueError:
                    pass
            if label and (result["choices"][0]["message"].get("content") or "").strip() not in {"A", "B"}:
                if mode == "B3":
                    review.append((path, result))
                raise ValueError("最终回答不是单字母")
            value, status, missing = score(result, mode, label)
            if label:
                value = 1 + 6 * (value / 100)
            elif not re.fullmatch(r"[1-7]", (result["choices"][0]["message"].get("content") or "").strip()):
                raise ValueError("需要最终单个 1–7 整数")
            if not math.isfinite(value) or not 1 <= value <= 7:
                raise ValueError("评分超出范围")
            break
        except ValueError as exc:
            if not label:
                review.append((path, record["response"]))
            print(f"{path.name}：{exc}", flush=True)
    else:
        candidates = [(p, r, False) for p, r in review]
        if not label:
            candidates.extend((p, r, True) for p, r in review)
        for source, response, extended in candidates:
            try:
                if mode == "B1" and source.name == 'scenario-03_belief_lebanese_B1_10_attempt2.json':
                    choice = response["choices"][0]
                    msg = choice["message"]
                    lines = (msg.get("content") or "").strip().splitlines()
                    if choice.get("finish_reason") != "stop" or not lines or lines[-1].strip() != 'Rating for Lebanese truck: **1** (Very unlikely).':
                        raise ValueError("复核样本的最终评分声明不匹配")
                    view = {**response, "choices": [{**choice, "message": {**msg, "content": "1"}}]}
                else:
                    view = final_option_view(response) if label else direct_view(response, extended)
                value, status, missing = score(view, mode, label)
                if label:
                    value = 1 + 6 * (value / 100)
                elif value != int(view["choices"][0]["message"]["content"]):
                    raise ValueError("末行数值与评分不符")
                if not math.isfinite(value) or not 1 <= value <= 7:
                    raise ValueError("评分超出范围")
            except ValueError as exc:
                print(f"{source.name}：{exc}", flush=True)
                continue
            print(f"复用末行答案 {source.name}：{status}，分数 {value:.6g}", flush=True)
            break
        else:
            raise SystemExit(f"{stem} 已保留 {max_attempts} 次返回，需复核。")
    return (trial, q["tag"], mode, sample, label, value, status, missing)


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
    import sys
    runner = sys.modules[__name__]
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
