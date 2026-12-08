import sys
from pathlib import Path

import wu1_flash_aligned as aligned

downloads = Path.home() / "Downloads"
source = downloads / "baker2_three_continue.py"
code = source.read_text(encoding="utf-8")

# 只在当前 low 进程中改调度，不修改原脚本。
changes = [
    ('MODES = ("B1", "B2", "B3", "B4")',
     'MODES = ("B3", "B4")'),
    ('planned = scenes * 6 * 4 * 3',
     'planned = scenes * 6 * len(MODES) * 3'),
    ('f"{args.experiment}_flash_medium_formal"',
     'f"{args.experiment}_flash_low_1024_reps3"'),
    ('f"scores_all_{scenes}_reps3.csv"',
     'f"scores_low_B3_B4_{scenes}_reps3.csv"'),
]
for before, after in changes:
    if code.count(before) != 1:
        raise SystemExit(f"本机续跑脚本与预期不同，未启动。未匹配：{before}")
    code = code.replace(before, after)

original_settings = aligned.settings

def low_settings(mode):
    if mode not in ("B3", "B4"):
        raise ValueError(f"low 进程只允许 B3/B4，收到 {mode}")
    params = original_settings(mode)
    body = params.get("extra_body", {})
    if (params.get("model") != "qwen3.8-flash"
            or body.get("enable_thinking") is not True
            or body.get("thinking_budget") != 16000
            or "reasoning_effort" in params or "reasoning_effort" in body):
        raise ValueError(f"{mode} 的原始 medium 设置与预期不同，已停止")
    return {**params, "extra_body": {**body, "thinking_budget": 1024}}

aligned.settings = low_settings
for mode in ("B3", "B4"):
    print(f"{mode} thinking_budget={low_settings(mode)['extra_body']['thinking_budget']}")

if len(sys.argv) < 2 or sys.argv[1] != "baker1":
    raise SystemExit("此脚本只运行 baker1")

exec(compile(code, str(source), "exec"),
     {"__name__": "__main__", "__file__": str(source)})
