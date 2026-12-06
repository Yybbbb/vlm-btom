# 流程

## 模型如何工作 {#flowcharts}

对每个试次，模型先得到关于主体心理状态的后验，再以该后验下的期望答案作为每个问题的预测评分。橙色粗边框的步骤由 VLM 提供，其余步骤由计算得出。[消融](bayesian-inference.zh.md#ablations)默认关闭，用于以其他方式读出似然或拟合 γ；[组件 0–3 的消融](reading-weights.zh.md)改变组件 0 组合格式的方式，或以其他方式给读法加权。

```mermaid
flowchart TB
  classDef vlm stroke:#e07b1f,stroke-width:3px

  pics["试次图片：全部帧，按顺序"]
  task["任务指导语文字、<br/>问题及其答案量表"]

  subgraph F["五种格式各自进行：positions、grid、scene graph、predicates、everything"]
    direction TB
    c0["0 · 格式：本试次要记录的对象与条目，<br/>依据图片、指导语和问题设计；<br/>不得使用答案量表中的词"]:::vlm
    c1["1 · 三次读图：读取条目的取值，<br/>依据指令文字、图片和格式"]:::vlm
    c2["2 · 检查：违反所声明类型或坐标系的取值记为未确定"]
    c3["3 · 每份有效读图写成文本，权重相等"]
    c6["6 · 给定一份读图，所观察行为在每个状态下的似然，只含文本：<br/>一次列出全部状态，VLM 先写出行为和替代行为，<br/>再给每个状态写一个百分比（1–99）"]:::vlm
    c7["7 · 每份读图的后验 ∝ 先验 × 似然（γ = 1）；<br/>各读图的后验等权平均"]
    c0 --> c1 --> c2 --> c3 --> c6 --> c7
  end

  c45["4–5 · 心理状态、先验和状态分数，每个任务一次，<br/>只含文本，依据指导语和题目：<br/>变量和档位，每种组合为一个状态；<br/>先验直接写百分比；每个状态在每道题上的答案"]:::vlm
  c8["8 · 5 种格式的后验等权平均；<br/>预测评分 = 该后验下的期望答案；<br/>分布题归一化为和为一"]
  out["该试次的预测评分"]

  pics --> c0
  task --> c0
  pics --> c1
  task --> c45 --> c6
  c7 --> c8 --> out
```

## 运行顺序

`vlmbtom.commands.run_task`

[表征格式选择](format-choice.zh.md)

| 阶段 | 内容 |
| --- | --- |
| 仅 VLM | 在带图片的指导语之后，对全部帧和答题图片做强迫选择；每个试次的问题与被试所见相同（餐车：按该试次的学生措辞）。由 `run_task --send-baseline-requests` 发送并存入 `ratings.json`；推断读取该文件或 `--ratings-file`。 |
| 提案（0） | 每种格式、每个试次一次思考请求，结构修正最多三次。 |
| 读图（1） | 每种格式、每个试次读三次（0–2），逐份校验。 |
| 评分一致性（消融） | 仅在 `--ablations rating_agreement` 时：对每份有效读法做强迫选择评分，并保存每个试次选中的格式，由 `run_ablations_0_3 --ablations rating_agreement` 计分（[格式选择](reading-weights.zh.md#format-choice)）。 |

`vlmbtom.commands.infer_mental_states`

| 阶段 | 内容 |
| --- | --- |
| 状态（4–5） | 每个任务一次并存档：变量和档位、枚举状态、先验和状态分数。 |
| 似然（6） | 每份读法一个写数请求，列出全部状态（`joint_percent`；`--likelihood` 可换成其他做法）。 |
| 预测（7–8） | 每份读法在 γ = 1 下做贝叶斯更新，在格式内混合读法，5 种格式再等权混合；另给出每种单一格式的行。γ 的挑选和其他似然都是消融。 |
| 评估 | 按题和每个主范围将预测与被试均值比较，并给出覆盖率和 Wu 结果分层。 |

`vlmbtom.commands.run_ablations_0_3`（[组件 0–3 的消融](reading-weights.zh.md)）

| 阶段 | 内容 |
| --- | --- |
| 格式选择（0） | `value_score`（不发请求）或 `rating_agreement`（`run_task` 保存的选择）：以其他方式组合或选择格式（[格式选择](reading-weights.zh.md#format-choice)）。 |
| 读法权重（2–3） | `rule_check`（每份读法一次关键步骤请求，每个试次一次规则请求，每份读法一次检查）、`picture_agreement`（每份读法一个请求）、`whole_reading_match`（每份读法两个）或 `behaviour_explanation`（不发请求）：用这些[读法权重](reading-weights.zh.md#weights)重算主模型的行，并用规则检查与同时运行的每项组件 3 检查的组合再算一遍（[组合](reading-weights.zh.md#combinations)）。 |
| 评估 | 每一行按与主模型相同的方式评分，并给出与主模型的配对差值（[结果行与输出](reading-weights.zh.md#rows)）。 |

两次运行使用同一模型。用任务标识替换 `<task>`。

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

推断读取 `run_task` 运行的 `ratings.json` 和 `representation/`，结果写入 `outputs/models/<model>/<task>/mental_states/`。`--ratings-file` 仅覆盖基线评分。用 `--candidates` 限定格式。两个程序都把 `--trials` 子集单独写入 `subsets/<所选试次的哈希值>/`。推断可用 `--output-dir` 指定输出根目录。`run_ablations_0_3` 读取主模型的 `mental_states/`，结果写入 `<task>/ablations_0_3/`。

## VLM 输入 {#inputs}

| 输入 | 发送给 VLM 的内容 |
| --- | --- |
| `frames` | 说明文字及该试次按顺序排列的全部帧：Wu 9–22 帧，`baker1` 2–33 帧，其余任务一帧。`baker1` 在最后附上被试作答时看到的图片，并加以说明。格式提案和读图使用相同的图片；格式提案还会说明图片的像素尺寸。 |
| 指导语 | 每个请求都带 CogGym 规则发送的指导语材料（[规则及各任务省去的内容](tasks.md#differences-from-participant-materials)）。回答被试问题的请求（仅 VLM、评分一致性消融）把各模块的图片附在其文字之后，标为 Instruction picture N，动图按全部帧发送；模型组件的请求在每张图处写“[picture not shown]”。 |
| 读法文本 | 仅评分一致性消融：一份读法的文字，有答题图片时放在其后。首行说明刺激，其后为各物体及其识别线索、格式有坐标系时的坐标系，以及各条目的取值或“undetermined”及其定义，条目有 `actor` 或自带坐标约定时一并列出。 |

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `results.py` | `load_representations(folder, *, format_candidates)` | 从运行目录按试次标识读取有效格式文本、记录与格式，以及被舍弃的尝试。 |
| `results.py` | `save` | 先写完整 JSON 文件再替换旧文件，有符号无穷大以字符串保存。 |

[命令与输出文件](../experiments.zh.md)
