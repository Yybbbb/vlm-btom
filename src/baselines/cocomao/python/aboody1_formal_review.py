"""Pilot the first converted Aboody1 trial with the aligned Wu settings."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import argparse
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
    data = json.loads((root / "outputs/tasks/aboody1/data.json").read_text())
    meta = data["metadata"]
    trials = [r["trial"] for r in data["records"]]
    qs = meta["queries"]
    if (len({t["id"] for t in trials}) != 19 or trials[0]["id"] != "trial_7"
            or [q["tag"] for q in qs] != ["left_knowledge", "right_knowledge"]):
        raise ValueError("任务版本或评分目标与预期不符")
    content = []
    for part in re.split(r"(\{\{picture \d+\}\})", meta["instructions"]):
        marker = re.fullmatch(r"\{\{picture (\d+)\}\}", part)
        if marker:
            content.append(image(root / meta["instruction_images"][int(marker[1])]))
        elif part.strip():
            content.append(text(part.strip()))
    content.extend(image(root / path) for path in trials[index]["images"])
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


def sample_one(root, out, trial, content, client, job):
    from wu1_flash_aligned import settings
    from wu1_flash_batch import score
    sample, q, mode = job
    label = ""
    question = q["prompt"]
    if mode in ("B2", "B3"):
        label = "A" if sample % 2 else "B"
        endpoints = [q["high_label"], q["low_label"]]
        if label == "B":
            endpoints.reverse()
        question += (f"\nWhich endpoint better describes Sarah's knowledge for this field?"
                     f"\nA. {endpoints[0]}\nB. {endpoints[1]}\nAnswer with only A or B.")
    else:
        question += "\nReturn only one number from 0 to 100."
    params = settings(mode)
    messages = [{"role": "user", "content": [*content, text(question)]}]
    fingerprint = hashlib.sha256(json.dumps([params, messages], sort_keys=True).encode()).hexdigest()
    stem = f"{trial}_{q['tag']}_{mode}_{sample:02}"
    review = []
    for attempt in range(1, 4):
        path = out / f"{stem}_attempt{attempt}.json"
        pilot = root / "outputs/aboody1_flash_medium_pilot" / path.name
        if not path.exists() and trial == "trial_7" and sample <= 2 and pilot.exists():
            path = pilot
        if path.exists():
            record = json.loads(path.read_text())
            if record["fingerprint"] != fingerprint:
                raise ValueError(f"缓存与当前输入不一致 {path}")
        else:
            print(f"请求 {stem}（第 {attempt} 次尝试）", flush=True)
            response = client.chat.completions.create(messages=messages, **params)
            record = dict(fingerprint=fingerprint, params=params, question=question,
                          response=response.model_dump(mode="json"))
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(record, ensure_ascii=False))
            os.replace(temp, path)
        try:
            result = record["response"]
            if label and (result["choices"][0]["message"].get("content") or "").strip() not in {"A", "B"}:
                if mode == "B3":
                    review.append((path, result))
                raise ValueError("最终回答不是单字母")
            value, status, missing = score(result, mode, label)
            if not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("评分超出范围")
            break
        except ValueError as exc:
            print(f"{path.name}：{exc}", flush=True)
    else:
        for source, response in review:
            try:
                value, status, missing = score(final_option_view(response), mode, label)
                if not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError("评分超出范围")
            except ValueError as exc:
                print(f"{source.name}：{exc}", flush=True)
                continue
            print(f"复用末行选项 {source.name}：{status}，分数 {value:.6g}", flush=True)
            break
        else:
            raise SystemExit("该样本已保留三次返回，需复核。")
    return (trial, q["tag"], mode, sample, label, value, status, missing)


def run(root, out, workers):
    from openai import OpenAI
    from wu1_flash_aligned import BASE_URL
    rows = []
    with OpenAI(base_url=BASE_URL, api_key=getpass("百炼北京区 API Key：").strip(),
                timeout=600, max_retries=2) as client, ThreadPoolExecutor(workers) as pool:
        for index in range(19):
            trial, content, queries = inputs(root, index)
            jobs = [(n, q, b) for n in range(1, 21) for q in queries
                    for b in ("B1", "B2", "B3", "B4")]
            work = partial(sample_one, root, out, trial, content, client)
            rows.extend(pool.map(work, jobs))
            print(f"已核对 {index + 1}/19 个场景，累计 {len(rows)} 条", flush=True)
    if len({r[:4] for r in rows}) != 3040:
        raise ValueError("评分组合不完整")
    dest = out / "scores_all_19.csv"
    with tempfile.NamedTemporaryFile(mode="w", dir=out, newline="", delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(("trial_id","target","baseline","sample_id","high_label","score","status","missing_options"))
        writer.writerows(rows)
    os.replace(f.name, dest)
    print(f"全量完成，{len(rows)} 条评分：{dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    root = Path.cwd()
    if args.run:
        out = root / "outputs/aboody1_flash_medium_formal"
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(root, out, args.workers)
    else:
        _, content, queries = inputs(root, 0)
        print("本地输入检查通过：trial_7")
        for q in queries:
            print(q["tag"], q["prompt"])
        print("输入图片数（含指导语配图）：", sum(item["type"] == "image_url" for item in content))
