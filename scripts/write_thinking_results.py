"""Write the thinking run's finished tasks into the results document (docs/VLM-BToM_实验结果.md).

Rebuilds section 1.2 (main model, VLM_THINKING=1) and section 2.6 (the request-free ablations of the thinking run)
from every task whose full thinking run has written mental_states/metrics.json; tasks not yet finished show as
running. Safe to run again at any time. Needs PYTHONPATH=src (scripts/run_main_model.sh sets it): the setup paragraph
takes the sampling settings and token limits from the code.
"""
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from vlmbtom.readouts.likelihood import JOINT_OUTPUT_TOKENS
from vlmbtom.readouts.mental_states import PRIOR_OUTPUT_TOKENS, SCORES_OUTPUT_TOKENS, VARIABLES_OUTPUT_TOKENS
from vlmbtom.vlm.client import DEFAULT_THINKING_BUDGET, MAX_OUTPUT_TOKENS, THINKING_SAMPLING_PARAMETERS

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "VLM-BToM_实验结果.md"
ON = REPO / "outputs/models/qwen3.8-flash-thinking"
OFF = REPO / "outputs/models/qwen3.8-flash"
TASKS = [("aboody1", "Aboody 寻蛋"), ("aboody2", "Aboody 海盗"), ("wu1", "Wu 1"), ("wu2", "Wu 2"), ("baker1", "Baker 餐车")]
MAIN = "format_choice/all_formats_mixed/bayesian"
FITTED = MAIN + "_fitted_gamma"
AS_PRIOR = "format_choice/no_behaviour_as_prior/all_formats_mixed/bayesian"
# The batch the setup paragraph describes, started 2026-12-06; its relaunches and single resends resume from the reply
# cache (outputs/logs/main_model_c03*.log, *_resend.log). A finished task whose inference ran under another run name
# stops the script, so the paragraph is not written over another batch's results.
BATCH = "c03-main-2026-12-06"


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
    sampling = "、".join(f"{k} {0 if v == 0 else v}" for k, v in THINKING_SAMPLING_PARAMETERS.items())
    # The sentence on Aboody 寻蛋's archive: its task_states.json was written 2026-12-06 00:04, during batch
    # c03-main-2026-12-05 (outputs/logs/main_model_c03.log, started 00:00), before commit 9ccd4e4 (01:14) raised the
    # thinking budget from 16,000; its replies' reasoning tokens, read from the reply cache, are at most 9,810.
    lines = ["### 1.2 开思考（`VLM_THINKING=1`）", "",
             f"设置：全局开关开思考，主模型的每个请求都思考；采样用千问开思考的建议值（{sampling}）；思考预算 {DEFAULT_THINKING_BUDGET:,}（服务上限）；"
             f"回复上限 ⓪① {MAX_OUTPUT_TOKENS:,}（服务上限），④ {VARIABLES_OUTPUT_TOKENS:,}、⑤ {PRIOR_OUTPUT_TOKENS:,}、状态分数 {SCORES_OUTPUT_TOKENS:,}、"
             f"⑥ {JOINT_OUTPUT_TOKENS:,}；总并发 32（baker1 一个进程 19，其余四个任务依次在另一个进程 13）。"
             f"批次 `{BATCH}`，2026-12-06 开始；中途的重启和单独重发都从回复缓存续跑（见 `outputs/logs/` 下的 `main_model_c03*.log` 和 `*_resend.log`）。"
             "④⑤ 和状态分数开思考重新生成，每个任务一次并存档；寻蛋的存档生成于 2026-12-06 00:04（批次 `c03-main-2026-12-05`），"
             "早于思考预算从 16,000 改为 262,144，"
             "其中最长的一次思考 9,810 token，没有到 16,000。", ""]
    lines += ["| 任务 | 状态数 | n | r [95% 区间] | MAE [95% 区间] | R² | 无预测的试次 | 先验兜底的试次 | 看不出行为的读法 | 常数行 MAE | 人类上限 r（校正后） | 不开思考的 r |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    notes, no_off = [], False
    for task, label in TASKS:
        metrics = load(ON / task, "metrics.json")
        if task not in done or metrics is None:
            names = [f"{label}：欲望", f"{label}：信念"] if task == "baker1" else [label]
            lines += [f"| {name} | | | 运行中或待跑 | | | | | | | | |" for name in names]
            continue
        run = load(ON / task, "run.json")["run"]
        if run != f"{BATCH}-{task}-inference":
            raise ValueError(f"{task}'s inference is run {run}, not batch {BATCH}: update BATCH and the setup paragraph")
        summary = load(ON / task, "summary.json")
        split = load(ON / task, "split_half.json")
        diagnostics = (load(ON / task, "diagnostics.json") or {"failures": []})["failures"]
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
            no_off = no_off or off_r == "—"
            lines.append(f"| {label}{'：' + name if name else ''} | {shape} | {row['n']} | {ci(m[MAIN]['r'], 2)} | {ci(m[MAIN]['mae'], d)} | "
                         f"{m[MAIN]['r2'][0]:.2f} | {row['missing']} | {fallback} | {checks.get('without_behaviour', '—')} / {checks.get('judged', '—')} | "
                         f"{m['constant']['mae'][0]:.{d}f} | {sh['r']:.2f}（{sh['corrected']:.2f}） | {off_r} |")
            if "fail r" in row:
                notes.append(f"{label} 按红色玩家结果分组的 r：失败组 {row['fail r']:.2f}、成功组 {row['success r']:.2f}。")
    if no_off:
        notes.append("“不开思考的 r”为 — 的任务：现在的流程（⓪–② 改动之后）还没有不开思考的运行。1.1 的不开思考运行（2026-12-02，"
                     "12-03 重新生成）早于这些改动，拿来比较会混用两版流程；它的输出文件不在本仓库的 `outputs/` 下。")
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
    text = re.sub(r"最后更新：[0-9-]+。", f"最后更新：{date.today().isoformat()}。", text)
    DOC.write_text(text)
    print("results document updated:", sorted(done))


if __name__ == "__main__":
    main()
