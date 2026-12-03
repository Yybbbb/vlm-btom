# 流程

## 模型如何工作 {#flowcharts}

对每个试次，模型先得到关于主体心理状态的后验，再以该后验下的期望答案作为每个问题的预测评分。橙色粗边框的步骤由 VLM 提供，其余步骤由计算得出。[消融](bayesian-inference.zh.md#ablations)默认关闭，用于改变组件 0 组合格式的方式、以其他方式给读法加权、以其他方式读出似然，或拟合 γ。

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
    c6["6 · 给定一份读图，所观察行为在每个状态下的似然，只含文本：<br/>至多 3 个关键步骤上所做动作的选项概率之积，<br/>给定该步之前的读图"]:::vlm
    c7["7 · 每份读图的后验 ∝ 先验 × 似然；<br/>按权重对各读图的后验取平均"]
    c0 --> c1 --> c2 --> c3 --> c6 --> c7
  end

  c45["4–5 · 心理状态与先验，每个试次一次，<br/>只含文本（餐车任务另含答题图片），<br/>依据环境：去掉主体动作的第一份读图；<br/>2–10 个联合状态，各带先验和每道题的答案"]:::vlm
  c8["8 · 对每个 λ，按 exp V(R) 加权各格式的后验，或取 V(R) 最高的格式，<br/>V(R) = log P(a ∣ R) − λ · C(R)；<br/>预测评分 = 该后验下的期望答案；<br/>分布题归一化为和为一"]
  out["该试次的预测评分"]

  pics --> c0
  task --> c0
  pics --> c1
  task --> c45 --> c6
  c3 -. "环境" .-> c45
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
| 评分一致性（消融） | 仅在 `--ablations rating_agreement` 时：对每份有效读法做强迫选择评分，并保存每个试次选中的格式。 |

`vlmbtom.commands.infer_mental_states`

| 阶段 | 内容 |
| --- | --- |
| 关键步骤与环境 | 为每份读法询问关键步骤；用每个试次第一份关键步骤有效的读法构建环境。 |
| 状态与似然（4–6） | 每个试次一次状态提案；每个状态 × 关键步骤 × 读法一道选项题。 |
| 预测（7–8） | 每份读法在 γ = 1 下做贝叶斯更新，在格式内混合读法，对每个 λ 按 V(R) 加权或选取格式；另给出每种单一格式的行。 |
| 读法权重（消融） | 仅在 `--ablations rule_check`（每个试次一次规则请求，每份读法一次检查）、`picture_agreement`（每份读法一个请求）、`whole_reading_match`（每份读法两个）、`structured_predictive_check_per_step`（每步每份读法两个）、`structured_predictive_check_rolled_forward`（每份读法两个）、`free_text_predictive_check_per_step`（每步每份读法两个）、`free_text_predictive_check_rolled_forward`（每份读法两个）或 `behaviour_explanation`（不发请求）时：用这些[读法权重](reading-weights.zh.md)重算每一行，并用规则检查与每项已开启的组件 3 检查的组合再算一遍（[组合](reading-weights.zh.md#combinations)）。 |
| 似然设计（消融） | 仅在 `--ablations likelihood_by_elimination`（第 1 轮再问一次 6c 的问题，所做动作仍缺失时在剩余选项上逐轮重问）、`likelihood_by_move_kind`（每个阶段两个请求：先问类别，再问类别内的动作）或 `likelihood_by_yes_no`（每个可选动作两个）时，按每个状态 × 关键步骤 × 读法：用这样读出的似然重算每一行，开启读法权重时也在每种权重下重算（[似然设计](bayesian-inference.zh.md#likelihood-designs)）。 |
| 评估 | 按题和每个主范围将预测与被试均值比较，并给出覆盖率和 Wu 结果分层。 |

两次运行使用同一模型。用任务标识替换 `<task>`。

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

推断读取 `run_task` 运行的 `ratings.json` 和 `representation/`，结果写入 `outputs/models/<model>/<task>/mental_states/`。`--ratings-file` 仅覆盖基线评分。用 `--candidates` 限定格式。两个程序都把 `--trials` 子集单独写入 `subsets/<所选试次的哈希值>/`。推断可用 `--output-dir` 指定输出根目录。

## VLM 输入 {#inputs}

| 输入 | 发送给 VLM 的内容 |
| --- | --- |
| `frames` | 说明文字及该试次按顺序排列的全部帧：Wu 9–22 帧，`baker1` 2–33 帧，其余任务一帧。`baker1` 在最后附上被试作答时看到的图片，并加以说明。格式提案和读图使用相同的图片。 |
| 指导语 | 每个请求都带 CogGym 规则发送的指导语材料（[规则及各任务省去的内容](tasks.md#differences-from-participant-materials)）。回答被试问题的请求（仅 VLM、评分一致性消融）把各模块的图片附在其文字之后，标为 Instruction picture N，动图按全部帧发送；模型组件的请求在每张图处写“[picture not shown]”。 |
| 读法文本 | 仅评分一致性消融：一份读法的文字，有答题图片时放在其后。首行说明刺激，其后为各物体及其识别线索、格式有坐标系时的坐标系，以及各条目的取值或“undetermined”及其定义，条目有 `actor` 或自带坐标约定时一并列出。 |

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `results.py` | `load_representations(folder, *, format_candidates)` | 从运行目录按试次标识读取有效格式文本、记录与格式，以及被舍弃的尝试。 |
| `results.py` | `save` | 先写完整 JSON 文件再替换旧文件，有符号无穷大以字符串保存。 |

[命令与输出文件](../experiments.zh.md)
