"""Compare the Qwen4-Max full run with the qwen3.8-flash thinking run (main model, gamma = 1), the original papers'
models and the human split-half ceiling, and collect the numbers for the Qwen4-Max results document.

Paired differences are Qwen4-Max minus flash, from the project's own scoring (vlmbtom.evaluation.scoring.summarize):
trials resampled 10,000 times with seed 0, both models scored on the same draws, as in the 4-7 ablations.

Usage (from the repository root, after scripts/qwen4max_full.py):  python3 scripts/qwen4max_compare.py
Writes outputs/models/qwen4-max-thinking/comparison/comparison.md and comparison.json.
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vlmbtom.evaluation.scoring import summarize  # noqa: E402

MODELS = REPO / "outputs" / "models"
FLASH = MODELS / "qwen3.8-flash-thinking"
QWEN4 = MODELS / "qwen4-max-thinking"
OUT = QWEN4 / "comparison"
TASKS = [("aboody1", "Aboody 寻蛋"), ("aboody2", "Aboody 海盗"), ("wu1", "Wu 1"), ("wu2", "Wu 2"), ("baker1", "Baker 餐车")]
MAIN = "format_choice/all_formats_mixed/bayesian"
FITTED = MAIN + "_fitted_gamma"
AS_PRIOR = "format_choice/no_behaviour_as_prior/all_formats_mixed/bayesian"
FORMATS = ["positions", "grid", "scene_graph", "predicates", "everything"]
# The original papers' fits, as the results document lists them (each paper's own way of reporting).
PAPER = {("aboody1", "pooled"): "0.94", ("aboody2", "pooled"): "0.86", ("wu1", "pooled"): "0.97",
         ("wu2", "pooled"): "0.72", ("baker1", "desire"): "0.91", ("baker1", "belief"): "0.78"}
RANGE = {"desire": 6.0, "belief": 1.0}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def scopes(task):
    return [("desire", "欲望"), ("belief", "信念")] if task == "baker1" else [("pooled", "")]


def digits(task, scope):
    return 3 if scope == "belief" else 2 if task == "baker1" else 1


def scope_metrics(metrics, task, scope):
    return metrics["groups"][scope]["metrics"] if task == "baker1" else metrics["metrics"]


def ci(values, d, signed=False):
    sign = "+" if signed else ""
    return f"{values[0]:{sign}.{d}f} [{values[1]:{sign}.{d}f}, {values[2]:{sign}.{d}f}]"


def rows(model, task, series=MAIN):
    """Return (tags, ids, human matrix, prediction matrix) for model's task, rows in the references' trial order."""
    folder = model / task / "mental_states"
    ratings, refs = load(folder / "ratings.json"), load(folder / "references.json")
    by_id = {str(i): row for i, row in zip(ratings["ids"], ratings["ratings"][series])}
    tags, ids = refs["tags"], [str(i) for i in refs["ids"]]
    human = np.array([[np.nan if v is None else v for v in row] for row in refs["human"]], dtype=float)
    predicted = np.array([[by_id[i][t] if by_id.get(i) and by_id[i].get(t) is not None else np.nan for t in tags]
                          for i in ids], dtype=float)
    return tags, ids, human, predicted


def columns(tags, scope):
    return [k for k, t in enumerate(tags) if scope == "pooled" or t.startswith(scope)]


def paired(task, scope):
    tags, ids, human, q = rows(QWEN4, task)
    tags_f, ids_f, human_f, f = rows(FLASH, task)
    if tags != tags_f or ids != ids_f or not np.allclose(human, human_f, equal_nan=True):
        raise ValueError(f"{task}: the two runs' trials or human means differ")
    cols = columns(tags, scope)
    result = summarize(human[:, cols], {"qwen4": q[:, cols], "flash": f[:, cols]}, [], scope, [("qwen4", "flash")])
    return result["metrics"]["qwen4"], result["metrics"]["flash"], result["paired"]["qwen4 minus flash"]


def trial_changes(task, count=3):
    """Return the trials whose mean range-scaled error fell most and rose most from flash to Qwen4-Max."""
    tags, ids, human, q = rows(QWEN4, task)
    _, _, _, f = rows(FLASH, task)
    scale = np.array([RANGE.get(t.split("_")[0], 100.0) for t in tags])
    error_q = np.nanmean(abs(q - human) / scale, axis=1)
    error_f = np.nanmean(abs(f - human) / scale, axis=1)
    change = error_q - error_f
    order = np.argsort(change)
    pick = lambda idx: [dict(trial=ids[k], flash=round(float(error_f[k]), 3), qwen4=round(float(error_q[k]), 3),
                             values={t: [round(float(human[k, j]), 3), round(float(f[k, j]), 3), round(float(q[k, j]), 3)]
                                     for j, t in enumerate(tags)}) for k in idx]
    return dict(better=pick(order[:count]), worse=pick(order[::-1][:count]),
                improved=int((change < 0).sum()), worsened=int((change > 0).sum()), trials=len(ids),
                mean_flash=float(np.nanmean(error_f)), mean_qwen4=float(np.nanmean(error_q)))


def states_summary(model, task):
    states = load(model / task / "task_states.json")
    priors = sorted(((s["prior"], s["state"]) for s in states["states"]), reverse=True)
    return dict(variables=[(v["name"], len(v["levels"])) for v in states["variables"]], states=len(states["states"]),
                top_prior=round(priors[0][0], 3), top_state=priors[0][1][:160],
                top3=round(sum(p for p, _ in priors[:3]), 3))


def usage():
    """Qwen4-Max requests actually sent, by task, run (pilot or full) and step, from usage.jsonl."""
    totals = defaultdict(lambda: defaultdict(float))
    windows = defaultdict(lambda: [float("inf"), 0.0])
    for line in (QWEN4 / "usage.jsonl").read_text().splitlines():
        entry = json.loads(line)
        argv = [str(a) for a in entry["argv"]]
        task = next((t for t, _ in TASKS if t in argv), None)
        if task is None:
            continue
        run = "pilot" if "--trials" in argv else "full"
        step = argv[0].rsplit(".", 1)[-1]
        for name in ("requests", "seconds", "prompt_tokens", "cached_tokens", "image_tokens", "completion_tokens",
                     "reasoning_tokens"):
            totals[(task, run, step)][name] += entry[name]
        if run == "full":
            window = windows[task]
            window[0], window[1] = min(window[0], entry["started"]), max(window[1], entry["ended"])
    return totals, windows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, text = {}, ["# Qwen4-Max 与 qwen3.8-flash（开思考）的对比数据\n"]
    text.append("\n## 主模型：四方对比\n\n| 任务 | n | flash r [区间] / MAE | Qwen4-Max r [区间] / MAE | Δr（Qwen4 − flash） | ΔMAE | "
                "原论文 r | 人类上限 r（校正后） | 常数行 MAE |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    for task, label in TASKS:
        metrics_q, metrics_f = load(QWEN4 / task / "mental_states" / "metrics.json"), load(FLASH / task / "mental_states" / "metrics.json")
        split = load(QWEN4 / task / "mental_states" / "split_half.json")
        for scope, name in scopes(task):
            d = digits(task, scope)
            q, f, diff = paired(task, scope)
            official = scope_metrics(metrics_q, task, scope)[MAIN]
            assert abs(official["r"][0] - q["r"][0]) < 1e-9 and abs(official["mae"][0] - q["mae"][0]) < 1e-9, task
            sh = split["groups"][scope] if task == "baker1" else split
            constant = scope_metrics(metrics_q, task, scope)["constant"]["mae"][0]
            n = int(np.isfinite(rows(QWEN4, task)[2][:, columns(rows(QWEN4, task)[0], scope)]).sum())
            data[f"{task}/{scope}"] = dict(qwen4=q, flash=f, paired=diff, ceiling=[sh["r"], sh["corrected"]],
                                           constant=constant, paper=PAPER[(task, scope)])
            text.append(f"| {label}{'：' + name if name else ''} | {n} | {ci(f['r'], 2)} / {f['mae'][0]:.{d}f} | "
                        f"{ci(q['r'], 2)} / {q['mae'][0]:.{d}f} | {ci(diff['r'], 3, True)} | {ci(diff['mae'], d + 1, True)} | "
                        f"{PAPER[(task, scope)]} | {sh['r']:.2f}（{sh['corrected']:.2f}） | {constant:.{d}f} |\n")

    text.append("\n## Qwen4-Max 主模型详表\n\n| 任务 | 状态数 | r [区间] | MAE [区间] | R² | 无预测的试次 | 先验兜底的试次 | 看不出行为的读法 | "
                "单一高分的读法 | flash 的看不出行为 / 单一高分 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    notes = []
    for task, label in TASKS:
        metrics = load(QWEN4 / task / "mental_states" / "metrics.json")
        summary = load(QWEN4 / task / "mental_states" / "summary.json")
        diagnostics = load(QWEN4 / task / "mental_states" / "diagnostics.json") or []
        checks = load(QWEN4 / task / "mental_states" / "joint_percent_checks.json") or {}
        checks_f = load(FLASH / task / "mental_states" / "joint_percent_checks.json") or {}
        states = states_summary(QWEN4, task)
        shape = " × ".join(str(n) for _, n in states["variables"]) + f" = {states['states']}"
        fallback = len({x["trial"] for x in diagnostics if x.get("kind") == "prior_fallback"
                        and x.get("method") == "all_formats_mixed/bayesian"})
        for scope, name in scopes(task):
            d = digits(task, scope)
            m = scope_metrics(metrics, task, scope)[MAIN]
            row = next(x for x in summary if x["scope"] == scope and x["series"] == MAIN)
            text.append(f"| {label}{'：' + name if name else ''} | {shape} | {ci(m['r'], 2)} | {ci(m['mae'], d)} | {m['r2'][0]:.2f} | "
                        f"{row['missing']} | {fallback} | {checks.get('without_behaviour')} / {checks.get('readings')} | "
                        f"{checks.get('exactly_one_high')} | {checks_f.get('without_behaviour')} / {checks_f.get('exactly_one_high')}"
                        f"（共 {checks_f.get('readings')}） |\n")
            if "fail r" in row:
                flash_row = next(x for x in load(FLASH / task / "mental_states" / "summary.json")
                                 if x["scope"] == scope and x["series"] == MAIN)
                notes.append(f"- {label} 按红色玩家结果分组的 r：Qwen4-Max 失败组 {row['fail r']:.2f}、成功组 {row['success r']:.2f}；"
                             f"flash 失败组 {flash_row['fail r']:.2f}、成功组 {flash_row['success r']:.2f}。\n")
    text.append("\n" + "".join(notes))

    text.append("\n## 不发请求的消融（r / MAE）\n\n| 任务 | 模型 | 主模型（γ = 1） | γ 留一挑选 | 挑出的 γ | 看不出行为按先验处理 |\n"
                "| --- | --- | --- | --- | --- | --- |\n")
    for task, label in TASKS:
        for model, model_name in ((QWEN4, "Qwen4-Max"), (FLASH, "flash")):
            metrics = load(model / task / "mental_states" / "metrics.json")
            chosen = Counter((load(model / task / "mental_states" / "sharpness.json") or {}).get(FITTED, []))
            counts = "、".join(f"{g}：{c}" for g, c in sorted(chosen.items(), key=lambda x: (x[0] is None, x[0] or 0))) or "—"
            for scope, name in scopes(task):
                d = digits(task, scope)
                m = scope_metrics(metrics, task, scope)
                cell = lambda s: f"{m[s]['r'][0]:.2f} / {m[s]['mae'][0]:.{d}f}" if s in m else "—"
                text.append(f"| {label}{'：' + name if name else ''} | {model_name} | {cell(MAIN)} | {cell(FITTED)} | {counts} | {cell(AS_PRIOR)} |\n")

    text.append("\n## 单张表（r / MAE，γ = 1）\n\n| 任务 | 模型 | " + " | ".join(FORMATS) + " | 五张混合 |\n| --- | --- | "
                + " | ".join("---" for _ in FORMATS) + " | --- |\n")
    for task, label in TASKS:
        for model, model_name in ((QWEN4, "Qwen4-Max"), (FLASH, "flash")):
            metrics = load(model / task / "mental_states" / "metrics.json")
            for scope, name in scopes(task):
                d = digits(task, scope)
                m = scope_metrics(metrics, task, scope)
                cells = [f"{m[s]['r'][0]:.2f} / {m[s]['mae'][0]:.{d}f}" if s in m and m[s]["r"][0] is not None else "—"
                         for s in [f"format_choice/{fmt}/bayesian" for fmt in FORMATS] + [MAIN]]
                text.append(f"| {label}{'：' + name if name else ''} | {model_name} | " + " | ".join(cells) + " |\n")

    text.append("\n## ④⑤ 状态和先验\n\n| 任务 | 模型 | 变量（档位数） | 状态数 | 最大先验 | 前三个状态的先验合计 | 先验最大的状态 |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n")
    for task, label in TASKS:
        for model, model_name in ((QWEN4, "Qwen4-Max"), (FLASH, "flash")):
            s = states_summary(model, task)
            variables = "、".join(f"{v}（{n}）" for v, n in s["variables"])
            text.append(f"| {label} | {model_name} | {variables} | {s['states']} | {s['top_prior']} | {s['top3']} | {s['top_state']} |\n")
            data[f"{task}/states/{model_name}"] = s

    text.append("\n## 读法\n\n| 任务 | 模型 | 读法 | 丢弃的读法 | 读图的其他失败 |\n| --- | --- | --- | --- | --- |\n")
    for task, label in TASKS:
        for model, model_name in ((QWEN4, "Qwen4-Max"), (FLASH, "flash")):
            failures = Counter(x.get("kind") for x in (load(model / task / "diagnostics.json") or {}).get("failures", [])
                               if x.get("kind") != "skipped_draws")
            checks = load(model / task / "mental_states" / "joint_percent_checks.json") or {}
            other = "、".join(f"{k} {v}" for k, v in failures.items() if k != "dropped_reading") or "无"
            text.append(f"| {label} | {model_name} | {checks.get('readings')} | {failures.get('dropped_reading', 0)} | {other} |\n")

    text.append("\n## 逐试次变化（误差 = 各题 |预测 − 真人| ÷ 量程的平均）\n\n")
    for task, label in TASKS:
        change = trial_changes(task)
        data[f"{task}/trials"] = change
        text.append(f"### {label}\n\n变好 {change['improved']} 个、变差 {change['worsened']} 个（共 {change['trials']} 个）；"
                    f"平均误差 flash {change['mean_flash']:.3f}，Qwen4-Max {change['mean_qwen4']:.3f}。\n\n")
        for kind in ("better", "worse"):
            for item in change[kind]:
                # The three most improved can all be worse when no trial improved (and the other way round).
                if kind == "better":
                    title = "变好最多" if item["qwen4"] < item["flash"] else "变差最少"
                else:
                    title = "变差最多" if item["qwen4"] > item["flash"] else "变好最少"
                values = "；".join(f"{t} 真人 {h} / flash {f} / Qwen4 {q}" for t, (h, f, q) in item["values"].items())
                text.append(f"- {title}：{item['trial']}（{item['flash']} → {item['qwen4']}）：{values}\n")
        text.append("\n")

    totals, windows = usage()
    text.append("## 用量（Qwen4-Max 实际发出的请求）\n\n| 任务 | 运行 | 步骤 | 请求 | 输入（缓存命中） | 输出（思考） | 平均每请求秒数 |\n"
                "| --- | --- | --- | --- | --- | --- | --- |\n")
    for (task, run, step), t in sorted(totals.items(), key=lambda x: ([k for k, _ in TASKS].index(x[0][0]), x[0][1], x[0][2])):
        text.append(f"| {task} | {run} | {step} | {t['requests']:.0f} | {t['prompt_tokens'] / 1e6:.2f}M（{t['cached_tokens'] / 1e6:.2f}M） | "
                    f"{t['completion_tokens'] / 1e6:.2f}M（{t['reasoning_tokens'] / 1e6:.2f}M） | {t['seconds'] / max(t['requests'], 1):.0f} |\n")
    all_tokens = defaultdict(float)
    for t in totals.values():
        for k, v in t.items():
            all_tokens[k] += v
    text.append(f"\n合计（试跑 + 全量）：{all_tokens['requests']:.0f} 个请求，输入 {all_tokens['prompt_tokens'] / 1e6:.2f}M"
                f"（缓存命中 {all_tokens['cached_tokens'] / 1e6:.2f}M），输出 {all_tokens['completion_tokens'] / 1e6:.2f}M"
                f"（思考 {all_tokens['reasoning_tokens'] / 1e6:.2f}M）。\n\n全量各任务起止：\n\n")
    for task, (start, end) in windows.items():
        text.append(f"- {task}：{(end - start) / 3600:.1f} 小时\n")
    data["usage"] = {f"{k[0]}/{k[1]}/{k[2]}": dict(v) for k, v in totals.items()}

    (OUT / "comparison.md").write_text("".join(text))
    (OUT / "comparison.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float))
    print(f"written to {(OUT / 'comparison.md').relative_to(REPO)}")


if __name__ == "__main__":
    main()
