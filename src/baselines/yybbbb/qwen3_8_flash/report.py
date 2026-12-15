"""Compare the four settings with the flash main models (gamma = 1, thinking on and off) on the same bootstrap draws,
and total the usage ledger: report.md and report.json in the results folder."""
import json

import numpy as np

from vlmbtom.config import OUTPUT_ROOT
from vlmbtom.evaluation.scoring import summarize
from vlmbtom.results import save, save_text

from ..common import MAIN, NAMES, TASK_ORDER, load
from .settings import CELLS, MAIN_MODELS, RESULTS, USAGE, cost


def matrix(ids, rows, wanted_ids, tags):
    by_id = {str(i): row for i, row in zip(ids, rows)}
    return np.array([[np.nan if by_id[i].get(t) is None else by_id[i][t] for t in tags] for i in wanted_ids], dtype=float)


def report():
    """Compare the four settings with the flash main models (gamma = 1, thinking on and off) on the same bootstrap."""
    columns = [(name, cell.label) for name, cell in CELLS.items()] + [(key, label) for key, label, _ in MAIN_MODELS]
    contrasts = [("main_think", name) for name in CELLS] + [
        ("written_think", "written_nothink"), ("logits_think", "logits_nothink"),
        ("written_nothink", "logits_nothink"), ("written_think", "logits_think")]
    contrast_labels = [f"主模型·开思考 − {CELLS[n].label}" for n in CELLS] + [
        "写分：开思考 − 不思考", "logits：开思考 − 不思考", "不思考：写分 − logits", "开思考：写分 − logits"]
    r_lines = ["| 任务 | " + " | ".join(label for _, label in columns) + " | 人类分半（校正） |",
               "| --- |" + " --- |" * (len(columns) + 1)]
    mae_lines = ["| 任务 | " + " | ".join(label for _, label in columns) + " | 常数行 |",
                 "| --- |" + " --- |" * (len(columns) + 1)]
    diff_lines = ["| 任务 | " + " | ".join(contrast_labels) + " |", "| --- |" + " --- |" * len(contrast_labels)]
    data_out = {}
    for task in TASK_ORDER:
        refs = load(OUTPUT_ROOT / "models" / MAIN_MODELS[0][2] / task / "mental_states" / "references.json")
        predictors, package, halves = {}, None, None
        for name in CELLS:
            folder = RESULTS / name / task
            ratings = load(folder / "ratings.json")
            if ratings and refs:
                predictors[name] = matrix(ratings["ids"], ratings["ratings"][f"frames/{name}"],
                                          [str(i) for i in refs["ids"]], refs["tags"])
                package = package or load(folder / "metrics.json")
                halves = halves or load(folder / "split_half.json")
        for key, _, folder in MAIN_MODELS:
            main = load(OUTPUT_ROOT / "models" / folder / task / "mental_states" / "ratings.json")
            if main and refs:
                predictors[key] = matrix(main["ids"], main["ratings"][MAIN], [str(i) for i in refs["ids"]], refs["tags"])
        if not refs or not any(name in predictors for name in CELLS):
            r_lines.append(f"| {NAMES[task]} | 未完成 |" + " |" * len(columns))
            continue
        tags = refs["tags"]
        human = np.array([[np.nan if v is None else v for v in row] for row in refs["human"]], dtype=float)
        scopes = [("desire", "欲望"), ("belief", "信念")] if task == "baker1" else [("pooled", "")]
        for scope, label in scopes:
            cols = [k for k, t in enumerate(tags) if scope == "pooled" or t.startswith(scope)]
            present = {k: v[:, cols] for k, v in predictors.items()}
            usable = [(a, b) for a, b in contrasts if a in present and b in present]
            result = summarize(human[:, cols], present, [], scope, usable)
            got, paired = result["metrics"], result["paired"]
            d = 3 if scope == "belief" else 2 if task == "baker1" else 1
            name = f"{NAMES[task]} {label}".strip()

            def cell_r(key):
                v = got.get(key, {}).get("r")
                return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" if v and v[0] is not None else "—"

            def cell_mae(key):
                v = got.get(key, {}).get("mae")
                return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]" if v and v[0] is not None else "—"

            half = (halves or {}).get("groups", {}).get(scope) if task == "baker1" else halves
            constant = ((package or {}).get("groups", {}).get(scope) if task == "baker1" else package or {})
            constant = (constant or {}).get("metrics", {}).get("constant", {}).get("mae")
            ceiling = (f"{half['r']:.3f}（{half['corrected']:.3f}）"
                       if half and half.get("r") is not None and half.get("corrected") is not None else "—")
            r_lines.append(f"| {name} | " + " | ".join(cell_r(k) for k, _ in columns) + f" | {ceiling} |")
            mae_lines.append(f"| {name} | " + " | ".join(cell_mae(k) for k, _ in columns)
                             + (f" | {constant[0]:.{d}f} |" if constant else " | — |"))
            diffs = []
            for a, b in contrasts:
                v = paired.get(f"{a} minus {b}", {}).get("r")
                diffs.append(f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" if v and v[0] is not None else "—")
            diff_lines.append(f"| {name} | " + " | ".join(diffs) + " |")
            data_out[f"{task}/{scope}"] = dict(metrics=got, paired=paired, split_half=half, constant_mae=constant)
    rows = [json.loads(line) for line in USAGE.read_text().splitlines()] if USAGE.exists() else []
    spent = {}
    for row in rows:
        entry = spent.setdefault(row["cell"], dict(requests=0, prompt_tokens=0, cached_tokens=0, completion_tokens=0,
                                                   reasoning_tokens=0, image_tokens=0))
        entry["requests"] += row["live_requests"]
        for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "image_tokens"):
            entry[k] += row["live"][k]
    usage_lines = ["| 设置 | 实发请求 | 输入 M（缓存） | 输出 M（思考） | 费用 ¥ |", "| --- | --- | --- | --- | --- |"]
    for name, cell in CELLS.items():
        u = spent.get(name)
        if u:
            usage_lines.append(f"| {cell.label} | {u['requests']} | {u['prompt_tokens'] / 1e6:.2f}（{u['cached_tokens'] / 1e6:.2f}）"
                               f" | {u['completion_tokens'] / 1e6:.2f}（{u['reasoning_tokens'] / 1e6:.2f}） | {cost(u):.1f} |")
    text = ("# qwen3.8-flash 基线：写分 / 读 logits × 不思考 / 开思考\n\n"
            "主模型 = γ = 1 联合写数（outputs/models/qwen3.8-flash[-thinking]/<task>/mental_states）。"
            "区间为试次重抽 10,000 次（种子 0），所有列用同一批抽样。\n\n## 相关 r [95% 区间]\n\n" + "\n".join(r_lines)
            + "\n\n## MAE [95% 区间]\n\n" + "\n".join(mae_lines)
            + "\n\n## 配对 Δr [95% 区间]\n\n" + "\n".join(diff_lines)
            + "\n\n## 实际用量（含试跑和重试；单价按《实验结果》第三节的假设）\n\n" + "\n".join(usage_lines) + "\n")
    save_text(RESULTS / "report.md", text)
    save(RESULTS / "report.json", dict(scores=data_out, usage=spent))
    print(text, end="")
