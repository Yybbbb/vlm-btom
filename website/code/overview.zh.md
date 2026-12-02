# 概览

## 术语

| 术语 | 含义 |
| --- | --- |
| 读数（reading） | 读图器对一个试次画面内容的描述。 |
| 候选（candidate） | 读图器选定场景前考虑的一种可能描述。 |
| 支持数（support） | 得到同一场景的回复数或标签采样次数。 |

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `src/vlmbtom/` | 任务、读图、表征与评估软件包 |
| `src/vlmbtom/tasks/` | 试次访问、刺激绘制与 Wu 画面解码 |
| `src/vlmbtom/scene_reading/` | 固定读图器，单独的命令：把试次图片读成场景，再重绘场景并按各任务规则核对读图结果。 |
| `src/vlmbtom/representation/` | 格式提案与读法（组件 0–1）、评分一致性消融，以及各任务的主体和动作。 |
| `src/vlmbtom/readouts/` | 仅 VLM 的强迫选择、状态与先验、关键步骤似然和贝叶斯推断。 |
| `src/vlmbtom/evaluation/` | 将评分与被试回答比较。 |
| `src/vlmbtom/vlm/` | 向模型发送请求，并从 SQLite 复用匹配的回复。 |
| `src/vlmbtom/commands/` | 任务运行、读图、数据转换和 API 检查 |
| `data/external/` | 原始材料与被试记录 |
| `outputs/tasks/` | 转换后的 Aboody 和 Baker 数据 |
| `outputs/models/<model>/<task>/` | 读法、预测、参考值与固定读图器记录 |
| `website/` | 双语 MkDocs 源文件 |

## 从图片到预测

[模型如何工作](pipeline.zh.md#flowcharts)

`run_task` 先直接对每个试次的图片评分（仅 VLM 基线），再为该试次提出五种格式并按每种格式读图。`infer_mental_states` 在这些读法上运行组件 4–8。两次运行使用同一模型，用任务标识替换 `<task>`。

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

推断读取 `run_task` 运行的 `ratings.json` 和 `representation/`，结果写入 `outputs/models/<model>/<task>/mental_states/`。`--ratings-file` 仅覆盖基线评分。固定读图器（`read_scenes`）是单独的命令，模型不使用它们。

## 组件与请求默认设置

| 组件 | 实现 |
| --- | --- |
| 0 · 表征 | 依据全部帧（`baker1` 另含答题图片）为每个试次提出四种选择性格式及 everything。按 V(R) = log P(a ∣ R) − λ C(R) 给每种格式打分，据此加权或选取格式。 |
| 1 · 读法 | 按每种可用格式读图三次。 |
| 2 · 规则 | 检查字段结构、类型及边界；不符合的取值记为未确定。格式不含计算条目。 |
| 3 · 读法权重 | 通过检查的读法等权，不做图像比较。 |
| 4 · 状态 | 按试次依据环境（第一份读法，去掉主体的动作）提出 2–10 个联合状态，每个状态对每道题给出答案。 |
| 5 · 先验 | 每个状态的正先验随状态一并给出，再归一化。 |
| 6 · 似然 | 在至多三个关键步骤上，给定该步之前的读法，将所做动作的选项概率相乘。 |
| 7 · 推断 | 对每份读法归一化先验 × 似然（γ = 1），再在格式内混合后验。 |
| 8 · 回答 | 对每个 λ，按 exp(V(R)) 混合各格式的后验，或取 V(R) 最高的格式；求量表答案的期望，再归一化分布题组。 |

[消融](bayesian-inference.zh.md#ablations)默认关闭：等权混合各格式和评分一致性选择可替代价值分数；拟合 γ 为每一行另加按留一试次拟合的 γ。

| 环节 | 参数 |
| --- | --- |
| 采样 | 每个请求：temperature 0.7、top_p 0.8、top_k 20、min_p 0、presence_penalty 1.5、repetition_penalty 1.0。未注明时种子为 0。 |
| format_choice | 提案思考/输出 8,000/12,000，最多三次。读图种子 0–2，输出上限 max(3,000, 512 + 16 × 槽位数)。 |
| Bayes | 状态思考/输出 8,000/8,000（按试次）；关键步骤 3,000/3,256。关键步骤似然输出一个 token，两种选项顺序。λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}。 |
| 固定读图器 | 种子 0–4；标签方案取最大概率并另抽五次。 |
| Wu | 定位/面板输出 256/100，角色和箱子裁图 320 × 320，墙暗度及二元多数阈值 0.5，字形距离 < 0.55。 |
| Aboody | 蛋场裁图 448 × 448，半格边距，连通区域至少 12 像素。海盗物体填充阈值 0.07。 |
| Baker | 校园裁图增加三分之一格边距并放大三倍；追踪要求半数像素匹配。餐厅细化最多展开 16 次。 |
| 评分 | 自助抽样及分半种子 0，区间取 2.5 和 97.5 百分位。 |
| 传输 | 超时或被服务中止的请求原样重发，共三次；仍失败时该项缺失并计数。 |
