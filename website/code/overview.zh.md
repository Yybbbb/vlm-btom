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
| `src/vlmbtom/readouts/` | 仅 VLM 的强迫选择、变量、状态、先验与状态分数、联合写数似然及其对照，以及贝叶斯推断。 |
| `src/vlmbtom/ablations_0_3/` | 组件 0–3 的消融，由 `run_ablations_0_3` 在主模型已保存的推断上运行：价值分数和评分一致性选择，以及来自规则检查、图像一致性、整份读法匹配和行为加权的读法权重。 |
| `src/vlmbtom/ablations_4_7/` | 组件 4–7 的消融，由 `run_ablations_4_7` 在主模型已保存的推断上运行。 |
| `src/vlmbtom/evaluation/` | 将评分与被试回答比较。 |
| `src/vlmbtom/vlm/` | 向模型发送请求，每个请求位于某次运行的某个位置；SQLite 回复缓存只用于续跑崩溃的运行。 |
| `src/vlmbtom/commands/` | 任务运行、消融运行、读图、数据转换和 API 检查 |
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
| 0 · 表征 | 依据全部帧（`baker1` 另含答题图片）为每个试次提出四种选择性格式及 everything。模型将 5 种格式等权混合；按价值分数 V(R) = log P(a ∣ R) − λ C(R) 给格式加权或选取格式是一项消融（[格式选择](reading-weights.zh.md#format-choice)）。 |
| 1 · 读法 | 按每种可用格式读图三次。 |
| 2 · 规则 | 检查字段结构、类型及边界；不符合的取值记为未确定。格式不含计算条目。规则检查消融让 VLM 写出每个试次的物理规则，并对每份读法逐条回答（[规则检查](rule-check.zh.md)）。 |
| 3 · 读法权重 | 通过检查的读法等权，模型不做图像比较。消融会替换这些权重（[组件 0–3 的消融](reading-weights.zh.md)）；其中两项让 VLM 将读法与该试次的图片比较：逐条断言（[图像一致性](picture-agreement.zh.md)）或整体（[整份读法匹配](whole-reading-match.zh.md)）。与规则检查一起运行时，这两项还各与其组合（[组合](reading-weights.zh.md#combinations)）。 |
| 4 · 状态 | 每个任务一次，纯文本：VLM 列出主体的变量和档位，每种组合为一个状态，各带每道题的答案（状态分数）。 |
| 5 · 先验 | 每个变量由 VLM 写出各档位在实验试次中所占的百分比（合计 100，跑 3 次取平均）；状态先验为各档位之积，再归一化。 |
| 6 · 似然 | 每份读法一次列出全部状态：VLM 先写出行为和替代行为，再给每个状态写一个百分比（1–99）（`joint_percent`）。 |
| 7 · 推断 | 对每份读法归一化先验 × 似然（γ = 1），再在格式内等权混合后验。 |
| 8 · 回答 | 5 种格式的后验等权混合；求量表答案的期望，再归一化分布题组。 |

[消融](bayesian-inference.zh.md#ablations)默认关闭：`yes_no`、`joint_percent_thinking` 和 `verbal_levels` 换用另一种组件 6 重算每一行；`fitted_gamma` 为每一行另加按留一试次拟合的 γ。[组件 0–3 的消融](reading-weights.zh.md)由 `run_ablations_0_3` 在已保存的推断上运行：价值分数 V(R) 和评分一致性选择可替代各格式的等权混合；规则检查（组件 2）、图像一致性和整份读法匹配（组件 3）以及按行为加权替代读法的等权；规则检查与某项组件 3 检查一起运行时，另加二者的组合。

| 环节 | 参数 |
| --- | --- |
| 采样 | 每个请求带本次运行的采样参数，由开关 `VLM_THINKING` 决定：关闭时 temperature 0.7、top_p 0.8、top_k 20、min_p 0、presence_penalty 1.5、repetition_penalty 1.0；开启时 temperature 1.0、top_p 0.95、top_k 20、min_p 0、presence_penalty 0.0、repetition_penalty 1.0。种子为 0，重复采样时为该次采样的序号，与主模型相同。 |
| format_choice | 提案（最多三次）与读图（三次，0–2，各至多纠正一次）：`max_tokens` 131,072（`MAX_OUTPUT_TOKENS`）；提案、读图及纠正请求是否思考跟随全局开关 `VLM_THINKING`（本项目的 `.env` 将其设为开启），预算为客户端默认值 16,000（`DEFAULT_THINKING_BUDGET`）。 |
| Bayes | 是否思考跟随 `VLM_THINKING`（主模型的似然也跟随），开启时预算为默认值 16,000；选项题始终不开。变量与状态分数每个任务一次（状态分数跑三次）；先验直接写百分比，跑三次；似然每份读法一个写数请求（思考/输出 16,000/2,048），最多三次；γ = 1（消融：γ ∈ {1, 2, 4, 8, 16} 留一拟合）；是否题对照输出一个 token，两种选项顺序；五级等级对照 3,000/3,256。 |
| 组件 0–3 的消融 | λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}。关键步骤（仅规则检查）、规则检查（规则与检查请求）和图像一致性始终思考，思考/输出 3,000/131,072（关键步骤）和 8,000/131,072（规则检查、图像一致性），输出为服务的上限；ε ∈ {0.5, 0.1, 0.01}。整份读法匹配：输出一个 token，两种选项顺序。 |
| 固定读图器 | 五次读图（0–4）；标签方案取最大概率并另抽五次。 |
| Wu | 定位/面板输出 131,072/131,072（服务的上限），角色和箱子裁图 320 × 320，墙暗度及二元多数阈值 0.5，字形距离 < 0.55。 |
| Aboody | 蛋场裁图 448 × 448，半格边距，连通区域至少 12 像素。海盗物体填充阈值 0.07。 |
| Baker | 校园裁图增加三分之一格边距并放大三倍；追踪要求半数像素匹配。餐厅细化最多展开 16 次。 |
| 评分 | 自助抽样及分半种子 0，区间取 2.5 和 97.5 百分位。 |
| 传输 | 超时、被服务中止、收到 HTTP 500、502、503 或 504，或连接中断的请求原样重发，共三次；后两类失败先等待，第一次失败后 1 秒，第二次失败后 2 秒。仍失败时该项缺失并计数。其他 HTTP 状态码（429 在其重试之后）或服务器无法连接时命令停止。 |
