# 从行为推断评分

`run_task` 写出读法，`infer_mental_states` 在其上运行组件 4–8。两次运行使用同一模型，用任务标识替换 `<task>`。

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

推断读取 `run_task` 运行的 `ratings.json` 和 `representation/`，结果写入 `outputs/models/<model>/<task>/mental_states/`。`--ratings-file` 仅覆盖基线评分。推断使用该任务的全部试次；`baker2` 没有动作列表，不做推断。

## 组件 4–8 {#per-trial}

状态与先验按试次、依据主体行动前的情境给出；似然取自主体关键步骤的选项对数概率。

!!! warning "环境与情境中的事后信息"
    两种文本都按条目类型、而非条目所描述的时间保留读法内容，因而可能显示某个主体最终所在的位置，或似然所计的那一步动作（见“环境”和“6b”两行）。此时似然（6c）可能在已看到所计动作的情况下读出，状态与先验（4–5）也可能在已看到结果的情况下给出。

| 组件 | 输入与计算 |
| --- | --- |
| 6a · 关键步骤 | 每份读法一次纯文本思考请求（预算 3,000，可纠正一次）：指导语文字（不含图片）、读法、任务的动作列表与图片编号。回复至多三步，每步给出动作首次出现的图片、所做动作及当时其他可行动作，均取自任务列表；另在 `reveals_action` 中列出其识别线索、定义或取值显示了动作或其改变的对象与条目。单图任务只有一步，位于图片 0。名称须存在于该格式中。 |
| 环境 | 取该试次第一份关键步骤回复有效的读法，格式顺序为 everything、predicates、scene_graph、positions、grid，并保存来源。按条目类型、而非条目所描述的时间保留：对象名称、坐标系的几何设置（不含描述），以及下列没有 `actor` 的条目的名称、类型和取值：每图一项的条目，只取第一张图（多图试次中，每图一项的集合按每图一项处理）；单个位置或线段；由位置或线段组成的集合（如墙壁布局）。其他条目一律略去：单个数值、布尔值和枚举，由其他元素组成的集合，以及带 `actor` 的条目。行动前已有但不是位置或线段的事实（如哪辆餐车停在哪个车位）也随之略去，这是有意的信息损失，不是泄漏。不含识别线索和条目定义，它们由格式作者在看过整个试次后写成。该读法 `reveals_action` 中的对象和条目，不论类型，一律略去。已知未决问题，尚未修正：保留的条目仍可能带有事后信息。没有 `actor` 的位置或线段可能记录某个主体最终所在的位置或其路径（`wu1` 的 `blue_final_cell`；`aboody1` 的 `arrow_segment`，即画出的箭头）；按图间变化记录的条目，第一张图的取值可能已是第一次变化（见 6b 行）；唯一的防护是 `reveals_action`，它由 VLM 写出，可能遗漏。因此文本首行“These entries describe the ‹stimulus› before ‹agent› acts”并无保证。 |
| 4–5 · 状态与先验 | 每个试次一次思考请求（预算 8,000，最多三次）：指导语文字（不含图片）、答题图片、环境、问题及量表。给出 2–10 个互斥联合状态，各带正先验和每题答案，先验归一化。该试次的全部读法和格式共用这组状态。 |
| 6b · 步骤前的情境 | 与环境相同，但每图一项的条目给出该步之前各图的取值，带 `actor` 的也包括在内；其他带 `actor` 的条目不显示。该读法 `reveals_action` 中的对象和条目一律略去。单图任务使用该读法的环境。环境的未决问题在此同样存在；保留的位置和线段完整显示，不按该步截断。按图间变化记录的条目虽按该步截断，仍可能含有显示所计动作的那次变化（`wu1` 中定义为第 i 帧到第 i + 1 帧变化的 `box_move`）。 |
| 6c · 似然 | 每个状态 × 关键步骤 × 读法一个纯文本选项问题：指导语文字（不含图片）、情境、“Assume this is true: ‹状态›”、“Which of these is the next move of ‹主体›?” 及按任务顺序列出的可行动作。关闭思考，输出一个 token，两种循环顺序取平均。P(a ∣ m, z) 为各关键步骤所做动作概率之积。服务返回概率最高的五个 token。其他可行动作的字母缺失时，取返回的第五高概率（其上界），记为 `bounded_alternatives`，该读法保留。所做动作的字母在任一顺序中缺失，或请求传输失败时，该读法没有似然。 |
| 7 · 后验 | 每份读法内将先验 × P(a ∣ m, z) 归一化。同一格式的读法等权混合。 |
| 0 · 价值 | V(R) = log P(a ∣ R) − λ · C(R)。P(a ∣ R) 为该格式各读法在 γ = 1 时 Σₘ P(m) P(a ∣ m, z) 的平均；C(R) 为该格式的条目数。λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}，全部报告。组件 6 的未决问题：P(a ∣ R) 是 VLM 为每份读法分别选出的各关键步骤概率之积，因此无论格式质量如何，V(R) 都可能偏向其读法列出较少步骤或较少其他可行动作的格式。 |
| 8 · 评分 | 对每个 λ，按 exp(V(R)) 在可用格式间重新归一化后加权各格式的后验，或取 V(R) 最高格式的后验。每道题的预测评分为该后验下的期望量表答案。分布题先减去量表最小值（低于零不超过 10⁻⁹ 的差值是舍入误差，记为零），再除以题组总和。餐车题的偏好保持 1–7，三个信念之和为一。 |

| 任务 | 主体 | 图中可见的行为 | 每步可选动作（取自指导语） | 关键步骤 |
| --- | --- | --- | --- | --- |
| `wu1`、`wu2` | 蓝色玩家 | 蓝色玩家及其移动的箱子在各帧中的格子 | 向上、下、左、右移动；原地不动；拿起箱子；向上、下、左、右推或拉箱子；放开箱子 | 至多 3 |
| `aboody1` | Sarah | 指向所选田地的箭头 | 搜索左侧田地；搜索右侧田地 | 1，位于图片 0 |
| `aboody2` | 海盗 | 画出的航线：先取地图或直达海滩 | 先驶向绿格取地图再到海滩；不取地图直达海滩 | 1，位于图片 0 |
| `baker1` | Harold | 学生在各帧中的格子及最后进餐 | 向上、下、左、右走；原地不动；在此处餐车进餐 | 至多 3 |

| 结果行（`…/bayesian_per_trial_key_steps`） | 含义 |
| --- | --- |
| `value_weighted_lambda_<λ>` | 模型：可用格式按 exp(V(R)) 加权并重新归一化。 |
| `best_by_value_lambda_<λ>` | 模型：V(R) 最高的格式；平局取条目较少者，再按名称。 |
| `<format>` | 单一格式的后验。 |
| `<weighting>/<row>` | 仅消融：以其他读法权重重算的上述某一行（[读法权重](reading-weights.zh.md#rows)）。 |

缺失的部分记入 `diagnostics.json` 并留空，不作填补：`no_environment`（没有关键步骤有效的读法）、`invalid_states`、`invalid_key_steps`、`no_key_steps`（读法中没有主体动作）、`zero_likelihood`、`uncovered_move`（所做动作的字母不在最高对数概率中）、`transport_failure` 和 `missing_step_answers`；读法权重检查另加 `no_rules` 和 `invalid_rule_check`（[规则检查](rule-check.zh.md)）、`invalid_picture_agreement`（[图像一致性](picture-agreement.zh.md)）、`invalid_whole_reading_match`（[整份读法匹配](whole-reading-match.zh.md)），以及 `invalid_structured_predictive_check_per_step`、`invalid_structured_predictive_check_rolled_forward`、`invalid_free_text_predictive_check_per_step` 和 `invalid_free_text_predictive_check_rolled_forward`（[预测检查](predictive-check.zh.md)）。`bounded_alternatives` 记录缺失的其他动作取上界的每个答案。没有状态的试次没有预测；没有似然的读法在其格式内失去权重。 `mental_states/summary.md` 对每一行按题和每个主范围给出 n（有限的试次–问题对数）、Pearson r、平均绝对误差及无预测的试次数；`constant` 行显示为 Random (constant)，即项目说明中的分数下限（[评分](scoring.zh.md)）。Wu 另按预测后依最终参考位置划分的红色玩家失败与成功分别报告 r。

## 消融 {#ablations}

每项消融默认关闭，用 `--ablations` 按名称开启。等权混合和评分一致性选择以另一种组合或选取格式的方式替代组件 0 的价值分数；规则检查、图像一致性、整份读法匹配、四项预测检查和按行为加权替代读法的等权（[读法权重](reading-weights.zh.md)）。其结果行与模型的行并列。`rule_check` 与某项组件 3 检查同时开启时，另加以二者权重之积计算的结果行（[组合](reading-weights.zh.md#combinations)）。

| `--ablations` | 命令 | 新增结果行（`…/bayesian_per_trial_key_steps`） | 规则 |
| --- | --- | --- | --- |
| `equal_mixing` | `infer_mental_states` | `all_formats_mixed` | 该试次有后验的 F 种格式各占 1/F。没有这样的格式时该试次没有预测。 |
| `rating_agreement` | 先 `run_task`，再 `infer_mental_states` | `chosen_by_rating_agreement` | [评分一致性选择](format-choice.zh.md#rating-agreement)：依据各格式读法的强迫选择评分，每个试次选一种格式；该行即该格式的后验。没有选中格式或选中格式没有后验的试次没有预测。 |
| `rule_check` | `infer_mental_states` | 模型每一行另加 `rule_check_by_count_eps_<ε>/<row>` 与 `rule_check_by_share_eps_<ε>/<row>`，ε ∈ {0.5, 0.1, 0.01} | [规则检查](rule-check.zh.md)，组件 2：每个试次一次思考请求写出规则，每份读法一次思考请求对每一步（或唯一的图）逐条回答“yes”或“no”；按个数权重 ε^v，按比例 ε^(v/n)，v 为 n 个回答中“no”的个数。没有回答的读法没有权重。每个试次 1 + 读法数个请求。 |
| `picture_agreement` | `infer_mental_states` | 模型每一行另加 `picture_agreement_by_count_eps_<ε>/<row>` 与 `picture_agreement_by_share_eps_<ε>/<row>`，ε ∈ {0.5, 0.1, 0.01} | [图像一致性](picture-agreement.zh.md)，组件 3：每份读法一次思考请求，给出该试次的图片，并把读法中每个已确定的取值列为编号断言，逐条回答“yes”或“no”；按个数权重 ε^v，按比例 ε^(v/n)，v 为 n 个回答中“no”的个数。没有回答的读法没有权重。每份读法 1 个请求。 |
| `whole_reading_match` | `infer_mental_states` | 模型每一行另加 `whole_reading_match/<row>` | [整份读法匹配](whole-reading-match.zh.md)，A/B 检查：给出该试次的图片和整份读法，问“Does the description match the pictures?”，不带思考；w = 两个字母间归一化的 P(Yes)，对两种选项顺序取平均。有字母不在最高对数概率中的读法没有权重。每份读法 2 个请求。 |
| `structured_predictive_check_per_step`、`structured_predictive_check_rolled_forward` | `infer_mental_states` | 模型每一行另加 `<ablation>_by_count_eps_<ε>/<row>` 与 `<ablation>_by_share_eps_<ε>/<row>`，ε ∈ {0.5, 0.1, 0.01} | [预测检查](predictive-check.zh.md)，组件 3：依据读法的状态和主体的动作，一次纯文本思考请求按读法的格式预测不带 `actor` 的逐图记录条目和每图一项的集合；一次思考请求对照图片逐个判断预测值，回答“yes”或“no”。逐步模式：每一步 t → t + 1 只看图 t + 1，v 和 n 对各步求和；整体前推模式：从图 0 一次预测之后所有图。按个数权重 ε^v，按比例 ε^(v/n)。没有回答的读法没有权重。逐步模式每步每份读法 2 个请求；整体前推每份读法 2 个。寻蛋和海盗任务（只有一张图）拒绝此项。 |
| `free_text_predictive_check_per_step`、`free_text_predictive_check_rolled_forward` | `infer_mental_states` | 模型每一行另加 `<ablation>_by_count_eps_<ε>/<row>` 与 `<ablation>_by_share_eps_<ε>/<row>`，ε ∈ {0.5, 0.1, 0.01} | [预测检查](predictive-check.zh.md#free-text)，组件 3：依据同样的状态和动作，一次纯文本思考请求用文字描述每张所问图应显示什么；一次不给出读法的思考请求将每张图对照其描述判断，回答“yes”或“no”。模式、权重和请求数与结构化检查相同。格式没有带 `actor` 的条目或没有回答的读法没有权重。寻蛋和海盗任务（只有一张图）拒绝此项。 |
| `behaviour_explanation` | `infer_mental_states` | 模型每一行另加 `behaviour_explanation/<row>` | [权重](reading-weights.zh.md#weights) w ∝ P(a ∣ z)，即该读法在 γ = 1 时的边际似然；不发请求。 |
| `fitted_gamma` | `infer_mental_states` | 每一行另加 `<row>_fitted_sharpness` | 每份读法内将先验 × (P(a ∣ m, z) ÷ 其最大值)^γ 归一化。对每个被预测的试次，从 γ ∈ {1, 2, 4, 8, 16} 中取在其他试次上平均拟合最好的值：每道题为 1 − 平均绝对误差 ÷ 量表跨度（分布题用概率）。平局取较小的 γ。价值权重仍用 γ = 1。`sharpness.json` 按试次列出每一行的 γ。 |
