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


def run(root, out, workers):
    from openai import OpenAI
    from wu1_flash_aligned import BASE_URL
    scenes, repeats = 73, 20
    rows = []
    with OpenAI(base_url=BASE_URL, api_key=getpass("百炼北京区 API Key：").strip(),
                timeout=600, max_retries=2) as client, ThreadPoolExecutor(workers) as pool:
        from concurrent.futures import FIRST_COMPLETED, wait
        from time import monotonic

        def tasks():
            for index in range(scenes):
                trial, content, queries = inputs(root, index)
                work = partial(sample_one, root, out, trial, content, client)
                for n in range(1, repeats + 1):
                    for q in queries:
                        for mode in ("B1", "B2", "B3", "B4"):
                            yield index, trial, work, (n, q, mode)

        source = enumerate(tasks())
        ordered = {}
        pending = {}
        reviews = []
        counts = [0] * scenes
        window_start = monotonic()
        window_valid = 0
        try:
            while True:
                while len(pending) < workers:
                    item = next(source, None)
                    if item is None:
                        break
                    seq, (index, trial, work, job) = item
                    n, q, mode = job
                    key = f"{trial}_{q['tag']}_{mode}_{n:02}"
                    pending[pool.submit(work, job)] = seq, index, key
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    seq, index, key = pending.pop(future)
                    try:
                        ordered[seq] = future.result()
                    except SystemExit as exc:
                        if "需复核" not in str(exc):
                            raise
                        reviews.append(key)
                        print(f"待复核 {key}，继续其余样本", flush=True)
                        continue
                    window_valid += 1
                    counts[index] += 1
                    if counts[index] == 24 * repeats:
                        print(f"场景 {index+1}/{scenes} 已齐，累计有效 {len(ordered)} 条", flush=True)
                elapsed = monotonic() - window_start
                if elapsed >= 300:
                    print(f"近 {elapsed/60:.1f} 分钟有效 {window_valid} 条（含缓存），"
                          f"累计待复核 {len(reviews)} 条", flush=True)
                    window_start = monotonic()
                    window_valid = 0
        finally:
            for future in pending:
                future.cancel()
        if reviews:
            print("需要复核的样本：", *sorted(reviews), sep="\n", flush=True)
            raise SystemExit(f"有效 {len(ordered)} 条，待复核 {len(reviews)} 条；原始缓存已保留。")
        rows = [ordered[i] for i in range(len(ordered))]
    if len({r[:4] for r in rows}) != 35040 or len(rows) != 35040:
        raise ValueError("评分组合不完整")
    dest = out / "scores_all_73.csv"
    with tempfile.NamedTemporaryFile(mode="w", dir=out, newline="", delete=False) as f:
        writer = csv.writer(f)
        writer.writerow(("trial_id","target","baseline","sample_id","high_label","score","status","missing_options"))
        writer.writerows(rows)
    os.replace(f.name, dest)
    print(f"已完成，{len(rows)} 条评分：{dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--review-stuck", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 65), default=2)
    args = parser.parse_args()
    root = Path.cwd()
    if args.review_stuck:
        trial, content, queries = inputs(root, 1)
        assert trial == "scenario-02", trial
        for tag, sample in (("desire_lebanese", 14), ("belief_lebanese", 16)):
            q = next(q for q in queries if q["tag"] == tag)
            row = sample_one(root, root / "outputs/baker1_flash_medium_formal", trial,
                             content, None, (sample, q, "B1"))
            print(f"本地复核通过：{trial} {tag} B1 第{sample}次，评分 {row[5]:g}")
    elif args.run:
        out = root / "outputs/baker1_flash_medium_formal"
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(root, out, args.workers)
    else:
        trial, content, queries = inputs(root, 0)
        print(f"本地输入检查通过：{trial}")
        for q in queries:
            print(q["tag"], q["prompt"])
        print("输入图片数（含指导语配图）：", sum(item["type"] == "image_url" for item in content))
