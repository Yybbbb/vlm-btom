"""Append to outputs/logs/likelihood_comparison.md the three component-6 methods of one task: the joint written likelihood
(joint_percent, main), the yes/no question (yes_no) and the five levels (verbal_levels), each at gamma = 1 and fitted."""
import json, sys
from pathlib import Path
import numpy as np

task = sys.argv[1]
repo = Path(__file__).resolve().parents[1]
root = repo / "outputs/models/qwen3.8-flash" / task / "mental_states"
metrics = json.loads((root / "metrics.json").read_text())
ref = json.loads((root / "references.json").read_text())
ratings = json.loads((root / "ratings.json").read_text())["ratings"]
human = np.array(ref["human"], dtype=float)
scopes = [("合并", metrics["pooled"])] if "pooled" in metrics else list(metrics.get("groups", {"全部": metrics}).items())
rows = [("联合写数，不开思考（主模型）", "format_choice/all_formats_mixed/bayesian"),
        ("联合写数，开思考", "format_choice/joint_percent_thinking/all_formats_mixed/bayesian"),
        ("是否题", "format_choice/yes_no/all_formats_mixed/bayesian"),
        ("五级等级", "format_choice/verbal_levels/all_formats_mixed/bayesian")]
rows = [(label, key) for label, key in rows if key in ratings]
lines = [f"\n## {task}\n", "| 似然 | 范围 | γ = 1：r | MAE | R² | γ 拟合：r | MAE | R² | 预测标准差 |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for label, key in rows:
    for scope, summary in scopes:
        m = summary["metrics"]
        a, b = m.get(key, {}), m.get(key + "_fitted_gamma", {})
        f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"
        pred = np.array([[r[t] if r and r.get(t) is not None else np.nan for t in ref["tags"]] for r in ratings.get(key, [])], dtype=float)
        sd = "—" if pred.size == 0 else " / ".join(f"{v:.2f}" if np.nanmax(np.abs(pred)) <= 1.5 else f"{v:.1f}" for v in np.nanstd(pred, axis=0))
        lines.append(f"| {label} | {scope} | {f(a.get('r', [None])[0])} | {f(a.get('mae', [None])[0], 2)} | {f(a.get('r2', [None])[0])} | "
                     f"{f(b.get('r', [None])[0])} | {f(b.get('mae', [None])[0], 2)} | {f(b.get('r2', [None])[0])} | {sd} |")
const = " / ".join(f"{s}: {summary['metrics']['constant']['mae'][0]:.2f}" for s, summary in scopes)
hsd = " / ".join(f"{v:.2f}" if np.nanmax(np.abs(human)) <= 1.5 else f"{v:.1f}" for v in np.nanstd(human, axis=0))
lines.append(f"\n常数行 MAE：{const}；真人平均分标准差：{hsd}")
for name, label in (("joint_percent_checks.json", "联合写数（不开思考）"), ("joint_percent_thinking_checks.json", "联合写数（开思考）")):
    checks = root / name
    if checks.is_file():
        c = json.loads(checks.read_text())
        lines.append(f"{label}自检：{c['judged']} / {c['readings']} 份读法有效回复；看不出行为 {c['without_behaviour']} 份；"
                     f"所有状态同分 {c['all_equal']} 份；恰好一个状态 ≥ {c['high']}% {c['exactly_one_high']} 份")
out = repo / "outputs/logs/likelihood_comparison.md"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("a") as stream:
    stream.write("\n".join(lines) + "\n")
print("\n".join(lines))
