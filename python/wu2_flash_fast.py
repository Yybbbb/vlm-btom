"""Launch the user's Wu1 fast runner with Wu2 inputs and a separate cache."""
from pathlib import Path

downloads = Path.home() / "Downloads"
source = downloads / "wu1_flash_fast.py"
if not source.is_file():
    raise SystemExit(f"找不到已用于 Wu1 的快速版：{source}")
code = source.read_text(encoding="utf-8")
for old, new in [
    ("docs/experiment1/intention/trials", "docs/experiment2/intention/trials"),
    ("wu1_flash_aligned_medium_v1", "wu2_flash_aligned_medium_v1"),
]:
    if code.count(old) != 1:
        raise SystemExit(f"Wu1 脚本结构与预期不同：{old}")
    code = code.replace(old, new)

# Frame counts in the authors' experiment2/intention directory, trials 1–24.
counts = (22,21,22,21,22,19,21,21,15,17,22,22,21,22,22,19,22,21,19,22,19,22,22,19)
for trial, count in enumerate(counts, 1):
    folder = Path("docs/experiment2/intention/trials") / str(trial)
    expected = {f"{i:02}.png" for i in range(count)}
    present = {p.name for p in folder.glob("*.png") if p.is_file() and p.stat().st_size}
    if expected != present:
        raise SystemExit(f"Wu2 第 {trial} 题的 PNG 与清单不符，请检查 {folder}")
print("Wu2 正式题 1–24 已检查。输出目录：wu2_flash_aligned_medium_v1", flush=True)
exec(compile(code, str(source), "exec"), {"__name__": "__main__", "__file__": str(source)})
