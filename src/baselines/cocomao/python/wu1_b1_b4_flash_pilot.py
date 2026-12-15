"""Pilot Wu 1 trial 1 with B1 and B4 from the dataset directory."""
import ast
import base64
import json
import re
from getpass import getpass
from pathlib import Path
from urllib.parse import urlparse

from openai import OpenAI

def b2_base_url(repo):
    """Read the working B2 URL without executing B2 or reading credentials."""
    source = repo / "b2.py"
    if not source.is_file():
        return None
    tree = ast.parse(source.read_text(encoding="utf-8"))
    url_constant = next(
        (node.value.value for node in tree.body if isinstance(node, ast.Assign)
         and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
         and any(isinstance(target, ast.Name) and target.id == "BASE_URL"
                 for target in node.targets)),
        None,
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "OpenAI":
            for keyword in node.keywords:
                if keyword.arg != "base_url":
                    continue
                value = keyword.value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    return value.value.strip()
                if isinstance(value, ast.Name) and value.id == "BASE_URL":
                    return url_constant
    return None


def main():
    repo = Path.cwd()
    paths = sorted((repo / "docs/experiment1/intention/trials/1").glob("*.png"))
    if [p.name for p in paths] != [f"{i:02}.png" for i in range(12)]:
        raise SystemExit("请从 Wu 仓库根目录运行，并检查第 1 题的 00.png 至 11.png。")
    base_url = b2_base_url(repo) or "https://dashscope.aliyuncs.com/compatible-mode/v1"
    url = urlparse(base_url)
    if url.scheme != "https" or url.path.rstrip("/") != "/compatible-mode/v1" or not (
        url.hostname == "dashscope.aliyuncs.com"
        or (url.hostname or "").endswith(".cn-beijing.maas.aliyuncs.com")
    ) or url.username or url.password or url.query or url.fragment:
        raise SystemExit("Use the Beijing OpenAI-compatible base_url from b2.py.")
    key = getpass("粘贴新的百炼北京区 API Key，然后按回车：").strip()
    if not key:
        raise SystemExit("未输入 Key。")
    client = OpenAI(api_key=key, base_url=base_url, timeout=150, max_retries=0)
    frames = []
    for path in paths:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        frames.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
    rules = ("These frames show one trial in chronological order. "
             "The red player is trying to reach the star before time runs out. "
             "Both players can move up, down, left, or right, or stay in place. "
             "Neither player can move through walls or boxes. The blue player can push or pull boxes. "
             "What was the blue player intending to do?")
    prompt = (rules + "\nRate Blue's intention on a scale from 0 to 100. "
              "0 means definitely intending to hinder Red and 100 means definitely intending to help Red. "
              "Return only one number from 0 to 100.")
    for mode, thinking in [("B1", False), ("B4", True)]:
        print(f"正在请求 {mode}，Wu 实验 1 第 1 题……", flush=True)
        settings = {"enable_thinking": thinking}
        if thinking:
            settings["thinking_budget"] = 1024
        result = client.chat.completions.create(
            model="qwen3.8-flash", messages=[{"role": "user", "content": [
                *frames, {"type": "text", "text": prompt}]}],
            temperature=0.7, max_tokens=2048, extra_body=settings)
        choice = result.choices[0]
        answer = (choice.message.content or "").strip()
        score = parse_score(answer) if choice.finish_reason == "stop" else None
        details = getattr(result.usage, "completion_tokens_details", None)
        count = getattr(details, "reasoning_tokens", None)
        observed = bool(getattr(choice.message, "reasoning_content", None) or count)
        valid = score is not None and thinking == observed
        path = repo / f"wu1_{mode.lower()}_flash_pilot.jsonl"
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"trial_id": 1, "mode": mode, "score": score,
                                   "verified": valid, "response": result.model_dump()}) + "\n")
        print(f"{mode} 试跑通过，帮助评分 {score:g}" if valid else
              f"{mode} 需核查：结束原因 {choice.finish_reason}，可见思考记录 {observed}，提取分数 {score}")


def parse_score(answer):
    lines = answer.strip().splitlines()
    last = lines[-1].strip() if lines else ""
    last = last.replace("**", "").strip()
    match = re.fullmatch(
        r"(?:(?:final\s+)?(?:rating|score|answer|value|result)\s*[:：]\s*)?"
        r"([0-9]{1,3}(?:\.[0-9]+)?)\.?",
        last, re.IGNORECASE)
    if match is None and lines:
        # Accept an opening score confirmed by an explicit concluding score.
        match = re.search(r"\b(?:score|rating) of ([0-9]{1,3}(?:\.[0-9]+)?)\.?$", last, re.I)
        opening = lines[0].strip().replace("**", "")
        if (match is None or not re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]+)?", opening)
                or float(opening) != float(match.group(1))):
            return None
    if match is None:
        return None
    value = float(match.group(1))
    return value if 0 <= value <= 100 else None


if __name__ == "__main__":
    main()
