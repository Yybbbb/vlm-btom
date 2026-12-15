import ast
import inspect
import runpy
import textwrap
from pathlib import Path

import baker1_resume_s07_rolling as runner

# 只修改本次 low 进程内的采样函数。
source = textwrap.dedent(inspect.getsource(runner.sample_one))
tree = ast.parse(source)
matches = []
for node in ast.walk(tree):
    if isinstance(node, ast.If):
        block = ast.get_source_segment(source, node) or ""
        if "baker1_flash_medium_pilot" in block:
            matches.append(node)

if not matches:
    raise SystemExit("本机采样函数里没有找到 medium pilot 分支，已在请求前停止。")

# 取直接包含 pilot 路径的最小 if 块，避免改到外层逻辑。
branch = min(matches, key=lambda n: n.end_lineno - n.lineno)
if branch.orelse:
    raise SystemExit("本机 pilot 分支结构与预期不同，已在请求前停止。")
branch.test = ast.Constant(value=False)
ast.fix_missing_locations(tree)

# 检查实际生效的函数仍保留缓存指纹校验。
patched = ast.unparse(tree)
if "fingerprint" not in patched or "缓存与当前输入不一致" not in patched:
    raise SystemExit("未确认缓存指纹校验，已在请求前停止。")

exec(compile(tree, inspect.getfile(runner), "exec"), runner.__dict__)
print("low 专用修复已生效：跳过 medium pilot，保留缓存指纹校验。", flush=True)

entry = Path.home() / "Downloads/baker1_low_reps3.py"
runpy.run_path(str(entry), run_name="__main__")
