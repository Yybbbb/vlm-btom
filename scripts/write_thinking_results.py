"""Write the thinking run's finished tasks into the results document (docs/VLM-BToM_实验结果.md).

Rebuilds section 1.2 (main model, VLM_THINKING=1) and section 2.6 (the request-free ablations of the thinking run)
from every task whose full thinking run has written mental_states/metrics.json; tasks not yet finished show as
running. Safe to run again at any time.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "VLM-BToM_实验结果.md"
ON = REPO / "outputs/models/qwen3.8-flash-thinking"
OFF = REPO / "outputs/models/qwen3.8-flash"
TASKS = [("aboody1", "Aboody 寻蛋"), ("aboody2", "Aboody 海盗"), ("wu1", "Wu 1"), ("wu2", "Wu 2"), ("baker1", "Baker 餐车")]
MAIN = "format_choice/all_formats_mixed/bayesian"
FITTED = MAIN + "_fitted_gamma"
AS_PRIOR = "format_choice/no_behaviour_as_prior/all_formats_mixed/bayesian"


def load(folder, name):
    path = folder / "mental_states" / name
    return json.loads(path.read_text()) if path.exists() else None


def scopes(task, metrics):
    if task == "baker1":
        return [("desire", "欲望", metrics["groups"]["desire"]["metrics"]), ("belief", "信念", metrics["groups"]["belief"]["metrics"])]
    return [("pooled", "", metrics["metrics"])]


def digits(task, scope):
    return 3 if scope == "belief" else 2 if task == "baker1" else 1


def ci(values, d):
    return f"{values[0]:.{d}f} [{values[1]:.{d}f}, {values[2]:.{d}f}]"


def short(m, series, d):
    return "—" if series not in m else f"{m[series]['r'][0]:.2f} / {m[series]['mae'][0]:.{d}f}"


def main_section(done):
    lines = ["### 1.2 开思考（`VLM_THINKING=1`）", "",
             "设置：采样用千问开思考的建议值（temperature 1.0、top_p 0.95、top_k 20、min_p 0、presence_penalty 0）；主模型每个请求的思考预算 16,000，"
             "即百炼的思考强度 `medium`；总并发 32（baker1 一个进程 19，其余四个任务依次在另一个进程 13）；2026-12-03 开始。"
             "④ 的变量和档位在开思考时重新生成（来自试跑，全量沿用）。", ""]
    lines += ["| 任务 | 状态数 | n | r [95% 区间] | MAE [95% 区间] | R² | 无预测的试次 | 先验兜底的试次 | 看不出行为的读法 | 常数行 MAE | 人类上限 r（校正后） | 不开思考的 r |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    notes = []
    for task, label in TASKS:
        metrics = load(ON / task, "metrics.json")
        if task not in done or metrics is None:
            names = [f"{label}：欲望", f"{label}：信念"] if task == "baker1" else [label]
            lines += [f"| {name} | | | 运行中或待跑 | | | | | | | | |" for name in names]
            continue
        summary = load(ON / task, "summary.json")
        split = load(ON / task, "split_half.json")
        diagnostics = load(ON / task, "diagnostics.json") or []
        checks = load(ON / task, "joint_percent_checks.json") or {}
        off = load(OFF / task, "metrics.json")
        states = json.loads((ON / task / "task_states.json").read_text())
        sizes = [str(len(v["levels"])) for v in states["variables"]]
        shape = " × ".join(sizes) + f" = {len(states['states'])}" if len(sizes) > 1 else sizes[0]
        fallback = len({x["trial"] for x in diagnostics if x.get("kind") == "prior_fallback" and x.get("method") == "all_formats_mixed/bayesian"})
        for scope, name, m in scopes(task, metrics):
            d = digits(task, scope)
            row = next(x for x in summary if x["scope"] == scope and x["series"] == MAIN)
            sh = split["groups"][scope] if task == "baker1" else split
            off_m = next(om for s, _, om in scopes(task, off) if s == scope) if off else {}
            off_r = f"{off_m[MAIN]['r'][0]:.2f}" if MAIN in off_m else "—"
            lines.append(f"| {label}{'：' + name if name else ''} | {shape} | {row['n']} | {ci(m[MAIN]['r'], 2)} | {ci(m[MAIN]['mae'], d)} | "
                         f"{m[MAIN]['r2'][0]:.2f} | {row['missing']} | {fallback} | {checks.get('without_behaviour', '—')} / {checks.get('readings', '—')} | "
                         f"{m['constant']['mae'][0]:.{d}f} | {sh['r']:.2f}（{sh['corrected']:.2f}） | {off_r} |")
            if "fail r" in row:
                notes.append(f"{label} 按红色玩家结果分组的 r：失败组 {row['fail r']:.2f}、成功组 {row['success r']:.2f}。")
    lines += [""] + notes + ([""] if notes else [])
    return "\n".join(lines)


def ablation_section(done):
    lines = ["### 2.6 开思考设置下的消融（不发请求）", "",
             "与 1.2 同一批读法、状态、先验和分数。γ 按 MAE 留一挑选同 2.2；看不出行为的读法按先验处理同 2.5。每格为 r / MAE。", "",
             "| 任务 | 主模型（γ = 1） | γ 留一挑选 | 挑出的 γ（γ：试次数） | 看不出行为按先验处理 |", "| --- | --- | --- | --- | --- |"]
    for task, label in TASKS:
        metrics = load(ON / task, "metrics.json")
        if task not in done or metrics is None:
            lines.append(f"| {label} | 运行中或待跑 | | | |")
            continue
        sharp = load(ON / task, "sharpness.json") or {}
        chosen = Counter(sharp.get(FITTED, []))
        counts = "、".join(f"{g}：{c}" for g, c in sorted(chosen.items(), key=lambda x: (x[0] is None, x[0] or 0))) or "—"
        for scope, name, m in scopes(task, metrics):
            d = digits(task, scope)
            lines.append(f"| {label}{'：' + name if name else ''} | {short(m, MAIN, d)} | {short(m, FITTED, d)} | {counts} | {short(m, AS_PRIOR, d)} |")
    return "\n".join(lines) + "\n"


def main():
    done = set(sys.argv[1:]) | {t for t, _ in TASKS if (ON / t / "mental_states" / "metrics.json").exists()}
    text = DOC.read_text()
    start = text.index("### 1.2 开思考")
    end = text.index("\n---\n", start)
    if "\n### 1.3" in text[start:end]:
        end = text.index("\n### 1.3", start)
    text = text[:start] + main_section(done) + text[end:]
    if "### 2.6 开思考设置下的消融" in text:
        a = text.index("### 2.6 开思考设置下的消融")
        b = text.index("### 2.7 尚未跑的消融", a)
        text = text[:a] + ablation_section(done) + "\n" + text[b:]
    else:
        text = text.replace("### 2.6 尚未跑的消融", ablation_section(done) + "\n### 2.7 尚未跑的消融")
    text = re.sub(r"最后更新：[0-9-]+。", "最后更新：2026-12-03。", text)
    DOC.write_text(text)
    print("results document updated:", sorted(done))


if __name__ == "__main__":
    main()
