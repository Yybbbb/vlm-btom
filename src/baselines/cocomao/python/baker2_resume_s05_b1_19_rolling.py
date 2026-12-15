"""Run Baker2 food-hall baselines with the aligned Wu settings."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import argparse
from itertools import permutations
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
    data = json.loads((root / "outputs/tasks/baker2/data.json").read_text())
    meta = data["metadata"]
    trials = [r["trial"] for r in data["records"]]
    if [t["id"] for t in trials] != [f"scenario-{n:02d}" for n in range(1, 20)]:
        raise ValueError("Baker2 场景清单不符")
    trial = trials[index]
    qs = meta["queries"]
    expected = {f"north_{n}_west_{w}_east_{e}" for n, w, e in permutations("ABC")}
    if (len(qs) != 6 or {q["tag"] for q in qs} != expected
            or any((q["min"], q["max"]) != (0, 10) or len(q["question_images"]) != 1 for q in qs)
            or len(trial["images"]) != 1 or bool(trial.get("instructions")) != (index < 3)):
        raise ValueError("配置、量表、路径图或条件指导语不符")
    content = [text(trial.get("instructions", meta["instructions"])), image(root / trial["images"][0])]
    return trial["id"], content, qs


def scoring_view(result, mode, label, q):
    """Select a declared answer and retain its actual candidate distribution."""
    choice = result["choices"][0]
    msg = choice["message"]
    raw = msg.get("content") or ""
    visible = raw.strip()
    if not label:
        match = re.fullmatch(r"(?:\*\*)?(10|[0-9])(?:\*\*)?[.]?", visible)
        if not match:
            raise ValueError("需要最终单个 0–10 整数")
        return {**result, "choices": [{**choice, "message": {**msg, "content": match[1]}}]}
    if choice.get("finish_reason") != "stop":
        raise ValueError("选项回答未正常结束")
    endpoints = {label: q["high_label"], ("B" if label == "A" else "A"): q["low_label"]}
    lines = list(re.finditer(r"[^\r\n]+", raw))
    lines = [line for line in lines if line[0].strip()]
    declarations = []
    for line in ([lines[0], lines[-1]] if lines else []):
        m = re.fullmatch(r"\s*(?:\*\*)?([AB])(?:\*\*)?\s*(?:[.:]\s*(.*?))?(?:\*\*)?\s*", line[0])
        if m and (not m[2] or m[2].strip().casefold() == endpoints[m[1]].strip().rstrip(".").casefold()):
            declarations.append((m[1], line.start() + m.start(1)))
    if not declarations or len({d[0] for d in declarations}) != 1:
        raise ValueError("缺少一致的首行或末行选项声明")
    letter, offset = declarations[0]
    pos = list((choice.get("logprobs") or {}).get("content") or [])
    markers = [i for i, p in enumerate(pos) if p["token"].strip() == "</think>"]
    if markers:
        pos = pos[markers[-1]+1:]
    while pos and pos[-1]["token"] in ("<|im_end|>", "<|endoftext|>"):
        pos.pop()
    pieces = [bytes(p["bytes"]) if p.get("bytes") is not None else p["token"].encode() for p in pos]
    stream = b"".join(pieces)
    answer = raw.encode()
    if not stream.rstrip().endswith(answer.rstrip()):
        raise ValueError("可见回答与 token 记录不匹配")
    start = len(stream.rstrip()) - len(answer.rstrip())
    target = start + len(raw[:offset].encode())
    cursor = 0
    for p, piece in zip(pos, pieces):
        if cursor <= target < cursor + len(piece):
            if piece.strip() != letter.encode() or p["token"].strip() != letter:
                break
            newmsg = {**msg, "content": letter}
            # Preserve the original marker for the shared scorer's thinking check.
            head = [{"token": "</think>"}] if markers else []
            return {**result, "choices": [{**choice, "message": newmsg,
                    "logprobs": {"content": head + [p]}}]}
        cursor += len(piece)
    raise ValueError("选项未对齐独立字母 token")


def sample_one(root, out, trial, content, client, job):
    from wu1_flash_aligned import settings
    from wu1_flash_batch import score
    sample, q, mode = job
    label = ""
    question = (q["prompt"] + f"\nScale: 0 = {q['low_label']}; 5 = {q['mid_label']}; 10 = {q['high_label']}.")
    if mode in ("B2", "B3"):
        label = "A" if sample % 2 else "B"
        endpoints = [q["high_label"], q["low_label"]]
        if label == "B":
            endpoints.reverse()
        question += (f"\nWhich endpoint better answers the question above?"
                     f"\nA. {endpoints[0]}\nB. {endpoints[1]}\nAnswer with only A or B.")
    else:
        question += "\nReturn only one integer from 0 to 10."
    params = settings(mode)
    messages = [{"role": "user", "content": [*content, image(root / q["question_images"][0]), text(question)]}]
    fingerprint = hashlib.sha256(json.dumps([params, messages], sort_keys=True).encode()).hexdigest()
    stem = f"{trial}_{q['tag']}_{mode}_{sample:02}"
    max_attempts = 9 if mode == "B2" else 3
    if stem == "scenario-04_north_A_west_B_east_C_B1_06":
        max_attempts = 4
    if stem in (
        "scenario-05_north_A_west_B_east_C_B1_08",
        "scenario-05_north_B_west_C_east_A_B1_19",
    ):
        max_attempts = 6
    fallback = None
    for attempt in range(1, max_attempts + 1):
        path = out / f"{stem}_attempt{attempt}.json"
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
            response = record["response"]
            if stem == "scenario-04_north_A_west_C_east_B_B4_09":
                choice = response["choices"][0]
                msg = choice["message"]
                lines = (msg.get("content") or "").strip().splitlines()
                if choice.get("finish_reason") == "stop" and lines:
                    final = lines[-1].strip()
                    if re.fullmatch(r"(?:10|[0-9])", final):
                        choice = {**choice, "message": {**msg, "content": final}}
                        response = {**response, "choices": [choice, *response["choices"][1:]]}
            result = scoring_view(response, mode, label, q)
            value, status, missing = score(result, mode, label)
            if label:
                value = value / 10
            elif not re.fullmatch(r"(?:[0-9]|10)", (result["choices"][0]["message"].get("content") or "").strip()):
                raise ValueError("需要最终单个 0–10 整数")
            if not math.isfinite(value) or not 0 <= value <= 10:
                raise ValueError("评分超出范围")
            break
        except ValueError as exc:
            print(f"{path.name}：{exc}", flush=True)
            if mode == "B1" and fallback is None:
                raw = record["response"]
                choice = raw["choices"][0]
                message = choice["message"]
                lines = (message.get("content") or "").strip().splitlines()
                if choice.get("finish_reason") == "stop" and lines:
                    last_line = lines[-1].strip()
                    if stem == "scenario-05_north_A_west_B_east_C_B1_09":
                        last_line = re.sub(r"^\*\s+(?=Answer\s*:)", "", last_line, flags=re.I)
                    match = re.fullmatch(r"(?:Answer\s*:\s*)?(10|[0-9])", last_line, re.I)
                    if match:
                        view = {**raw, "choices": [{**choice, "message": {**message, "content": match[1]}}]}
                        try:
                            candidate = score(view, mode, label)
                        except ValueError:
                            pass
                        else:
                            if candidate[0] == int(match[1]):
                                fallback = (path, candidate)
            if attempt == max_attempts:
                if fallback is not None:
                    source, (value, status, missing) = fallback
                    print(f"复用 B1 末行评分 {source.name}：{value:g}", flush=True)
                    break
                raise SystemExit("该样本已达到尝试上限，原始返回已保留，需复核。")
    return (trial, q["tag"], mode, sample, label, value, status, missing)


def run(root, out, workers, pilot):
    from openai import OpenAI
    from wu1_flash_aligned import BASE_URL
    scenes, repeats = (1, 2) if pilot else (19, 20)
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
    if len({r[:4] for r in rows}) != scenes * 24 * repeats:
        raise ValueError("评分组合不完整")
    dest = out / ("pilot.csv" if pilot else "scores_all_19.csv")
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
    mode.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 65), default=2)
    args = parser.parse_args()
    root = Path.cwd()
    if args.pilot or args.run:
        out = root / "outputs/baker2_flash_medium_formal"
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(root, out, args.workers, args.pilot)
    else:
        for index in range(19):
            trial, content, queries = inputs(root, index)
            for q in queries:
                image(root / q["question_images"][0])
        print("Baker2 本地检查通过：19 个场景，114 个评分目标。")
