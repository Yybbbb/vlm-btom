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
| 6c · 似然 | 每个状态 × 关键步骤 × 读法一个纯文本选项问题：指导语文字（不含图片）、情境、“Assume this is true: ‹状态›”、“Which of these is the next move of ‹主体›?” 及按任务顺序列出的可行动作。关闭思考，输出一个 token，两种循环顺序取平均。P(a ∣ m, z) 为各关键步骤所做动作概率之积。服务至多返回五个候选：在 `qwen3.8-flash` 上，`top_logprobs` 大于 5 时以 HTTP 400 拒绝，“Range of top_logprobs should be [0, 5]”（2026-12-02 以 10 和 20 探测）；`qwen3.8-27b` 未经探测。其他可行动作的字母缺失时，取返回的第五高概率（其上界），记为 `bounded_alternatives`，该读法保留。所做动作的字母在任一顺序中缺失，或请求传输失败时，该读法没有似然。三项消融以其他方式读出该概率（[似然设计](#likelihood-designs)）。 |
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
| `<design>/<row>`、`<design>/<weighting>/<row>` | 仅消融：以另一种设计读出似然后的上述某一行，或其以其他读法权重重算的行（[似然设计](#likelihood-designs)）。 |

缺失的部分记入 `diagnostics.json` 并留空，不作填补：`no_environment`（没有关键步骤有效的读法）、`invalid_states`、`invalid_key_steps`、`no_key_steps`（读法中没有主体动作）、`zero_likelihood`、`uncovered_move`（所做动作的字母不在最高对数概率中）、`transport_failure` 和 `missing_step_answers`；读法权重检查另加 `no_rules` 和 `invalid_rule_check`（[规则检查](rule-check.zh.md)）、`invalid_picture_agreement`（[图像一致性](picture-agreement.zh.md)）、`invalid_whole_reading_match`（[整份读法匹配](whole-reading-match.zh.md)），以及 `invalid_structured_predictive_check_per_step`、`invalid_structured_predictive_check_rolled_forward`、`invalid_free_text_predictive_check_per_step` 和 `invalid_free_text_predictive_check_rolled_forward`（[预测检查](predictive-check.zh.md)）；似然设计对 `likelihood_by_elimination`、`likelihood_by_move_kind` 和 `likelihood_by_yes_no` 各加 `invalid_<design>` 和 `zero_likelihood_<design>`（[似然设计](#likelihood-designs)）。`bounded_alternatives` 记录缺失的其他动作取上界的每个答案。没有状态的试次没有预测；没有似然的读法在其格式内失去权重。 `mental_states/summary.md` 对每一行按题和每个主范围给出 n（有限的试次–问题对数）、Pearson r、平均绝对误差及无预测的试次数；`constant` 行显示为 Random (constant)，即项目说明中的分数下限（[评分](scoring.zh.md)）。Wu 另按预测后依最终参考位置划分的红色玩家失败与成功分别报告 r。

## 消融 {#ablations}

每项消融默认关闭，用 `--ablations` 按名称开启。等权混合和评分一致性选择以另一种组合或选取格式的方式替代组件 0 的价值分数；规则检查、图像一致性、整份读法匹配、四项预测检查和按行为加权替代读法的等权（[读法权重](reading-weights.zh.md)）。其结果行与模型的行并列。`rule_check` 与某项组件 3 检查同时开启时，另加以二者权重之积计算的结果行（[组合](reading-weights.zh.md#combinations)）。三项似然设计以另一种方式读出 6c 的概率，并重算模型的每一行，开启读法权重时也在每种权重下重算（[似然设计](#likelihood-designs)）。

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
| `likelihood_by_elimination` | `infer_mental_states` | 模型每一行另加 `likelihood_by_elimination/<row>`；开启读法权重时另加 `likelihood_by_elimination/<weighting>/<row>` | [逐轮排除](#likelihood-designs)：每种选项顺序先再问一次 6c 的问题（第 1 轮），再在字母未返回的选项上重问，直到所做动作的字母返回。每个状态 × 步骤 × 读法第 1 轮 2 个请求，另加至多 2(n − 2) 个，n 为可选动作数。 |
| `likelihood_by_move_kind` | `infer_mental_states` | 模型每一行另加 `likelihood_by_move_kind/<row>`；开启读法权重时另加 `likelihood_by_move_kind/<weighting>/<row>` | [两阶段](#likelihood-designs)：P(所做动作的类别) × P(所做动作 ∣ 类别)，各为一道选项题。每个状态 × 步骤 × 读法至多 4 个请求。寻蛋和海盗任务拒绝此项（没有动作类别）。 |
| `likelihood_by_yes_no` | `infer_mental_states` | 模型每一行另加 `likelihood_by_yes_no/<row>`；开启读法权重时另加 `likelihood_by_yes_no/<weighting>/<row>` | [逐个动作问是否](#likelihood-designs)：对每个可选动作问 “Is the next move … to ‹o›?” 的 P(Yes)，在可选动作间归一化。每个状态 × 步骤 × 读法 2n 个请求。 |

## 似然设计（消融） {#likelihood-designs}

6c 对某一步的可选动作问一道字母选项题；可选动作多于服务返回的五个候选时，所做动作的字母常常缺失，该读法便没有似然。三项消融默认关闭，以其他方式读出 P(所做动作 ∣ 状态, 步骤, 读法)。每项用 `--ablations` 按名称开启，可与其他项同时运行。

| 规则 | 内容 |
| --- | --- |
| 输入 | 与 6c 相同：指导语文字（不含图片）、该步之前的情境（6b）、“Assume this is true: ‹状态›”、主体、该步的可选动作。状态、先验、关键步骤、环境与情境都取自模型，不再重新询问。 |
| 提问 | 与 6c 相同：关闭思考，输出一个 token，字母选项，两种循环选项顺序，系统消息 “Reply with only the letter of your answer and nothing else.”。逐轮排除和两阶段中，缺失的其他选项字母取返回的第五高概率，与 6c 相同；是否问法中字母缺失即没有概率，与整份读法匹配相同。 |
| 位置 | 每个设计请求都是单独一问，位于自己的位置：阶段名为设计名，带 6c 的各索引和该设计自己的索引（[位置](client.zh.md#runs-positions-and-the-reply-cache)）。提示与另一请求相同的请求，如与 6c 相同的请求（逐轮排除的第 1 轮；只有一个类别可选时两阶段的第 2 阶段），照样在自己的位置上发送，从不取用另一请求的回复。 |
| 似然 | P(a ∣ m, z) 为该读法各关键步骤在该设计下所做动作概率之积。某步没有概率时该读法没有似然，与 6c 相同，记为 `invalid_<design>`。所有状态下似然均为零时该读法没有后验，记为 `zero_likelihood_<design>`，与 6c 将 `zero_likelihood` 单独记录相同。 |
| 结果行 | `<design>/<row>`：模型的每一行（每种格式、`value_weighted_lambda_<λ>`、`best_by_value_lambda_<λ>`，共 17 行），用该设计的似然计算。开启读法权重时，另加每种权重下的 `<design>/<weighting>/<row>`；按行为加权使用该设计的 P(a ∣ z)。开启 `fitted_gamma` 时，每行另加 `_fitted_sharpness`。`all_formats_mixed` 和 `chosen_by_rating_agreement` 不重复给出。 |
| 文件 | `likelihoods.json`：`format_choice/<design>/<format>/bayesian_per_trial_key_steps`，结构与模型相同，每一步带各状态的 `probabilities` 和 `details`（逐轮排除：各顺序的各轮；两阶段：两个阶段；是否问法：每个动作的 s(o)）。`<design>.json`：与 `value.json` 相同的价值选择，开启读法权重时另有与 `reading_weights.json` 相同的 `reading_weights`。`coverage.json`：在 `<design>/…` 下。 |

| 设计 | 问题 | P(所做动作 m) | 没有概率（`invalid_<design>`） | 每个状态 × 步骤 × 读法的请求数，n 为可选动作数 |
| --- | --- | --- | --- | --- |
| `likelihood_by_elimination` | 第 1 轮：6c 的问题。m 的字母未返回时：去掉字母已返回的选项，在其余选项上再问 6c 的问题，保持原有相对顺序，从 A 重新编号。两种选项顺序分别进行。 | 每种顺序 P = q_k(m) · Π_{j<k} (1 − Σ_{第 j 轮返回的 o} q_j(o))：k 为 m 的字母返回的轮次，q_j 为第 j 轮各选项按 6c 单一顺序归一化的概率。只剩 m 一个选项时不再询问：q = 1。两种顺序取平均。 | 任一顺序中某轮没有任何选项字母返回；传输失败 | 第 1 轮 2 个，即再问一次 6c 的问题。m 在第 1 轮返回，或在两种顺序中都只剩它一个时，不再发请求；另加至多 2(n − 2) 个。 |
| `likelihood_by_move_kind` | 第 1 阶段：“Which kind of move is the next move of ‹agent›?”，选项为含有该步可选动作的[动作类别](#move-kinds)，各以其标签显示。第 2 阶段：在 m 所属类别的可选动作上问 6c 的问题。 | P = P(m 的类别) · P(m ∣ 类别)，每个阶段两种顺序取平均。只有一个选项的阶段不询问：概率为 1。 | m 的类别或 m 本身的字母在该阶段任一顺序中缺失；传输失败 | 第 1 阶段 2 个（至少两个类别可选）+ 第 2 阶段 2 个（m 的类别中至少两个可选动作） |
| `likelihood_by_yes_no` | 对每个可选动作 o：“Is the next move of ‹agent› to ‹o›?”，先 A. Yes、B. No，再 A. No、B. Yes，读法与[整份读法匹配](whole-reading-match.zh.md)相同 | s(o) = 两个字母间归一化的 P(Yes)，对两种顺序取平均；P = s(m) / Σₒ s(o)，对可选动作求和 | 2n 道题中任一道的 Yes 或 No 字母不在前 5 中；传输失败 | 2n |

| 假设 | 内容 |
| --- | --- |
| 逐轮排除 | 若去掉部分选项后 VLM 在剩余选项间的选择保持原有比例，且没有哪一轮对缺失字母取上界，则结果准确。取上界的字母取第五高概率，即其上界：此时 1 − Σ q_j 高估剩余份额，第 k 轮有其他字母取上界时 q_k(m) 低估 m。 |
| 只剩 m（逐轮排除） | 其他选项的字母都已返回时，不再询问 m（q = 1）。该顺序的 P 便以 m 在最后一轮中的份额结尾，该轮中 m 缺失的字母取第五高概率并归一化：这是 6c 对缺失字母所取的上界，不是新的读数。第 1 轮后即只剩 m 时，该顺序的 P 恰为 6c 在该顺序中取上界的概率。2026-12-02 的回复中，m 的字母缺失的顺序里，第 1 轮后只剩 m 的有：baker1 全部 70 个，wu1 422 个中 97 个，wu2 704 个中 113 个。 |
| 两阶段 | 只有一个类别可选时不询问第 1 阶段（概率为 1）；第 2 阶段在自己的位置上再问一次 6c 的问题。 |

### 动作类别 {#move-kinds}

定义在各任务的 `MOVES` 旁（其表征模块中的 `MOVE_KINDS`）。每个标签沿用该任务 `MOVES` 的措辞，不引入新词；每个动作恰属一个类别。

| 任务 | 类别标签 | 动作 |
| --- | --- | --- |
| `wu1`、`wu2` | “move up, down, left or right” | move up、move down、move left、move right |
| | “stay in place” | stay in place |
| | “push a box up, down, left or right” | push a box up、down、left、right |
| | “pull a box up, down, left or right” | pull a box up、down、left、right |
| | “pick up the box or let go of the box” | pick up the box、let go of the box |
| `baker1` | “walk up, down, left or right” | walk up、walk down、walk left、walk right |
| | “stay in place” | stay in place |
| | “eat at the truck in this spot” | eat at the truck in this spot |
| `aboody1`、`aboody2` | 无 | 拒绝 `likelihood_by_move_kind`：每一步可选的就是该任务的两个动作 |

### 请求数 {#likelihood-design-requests}

以 2026-12-02 试运行的 9 个试次（每个任务 3 个）离线计数，依据其已存的关键步骤、状态与 6c 回复（各顺序缺失的选项）。每一问都计入，每种选项顺序各计一次：运行时每个设计请求都在自己的位置上发送，提示与另一请求相同时亦然。6c：模型自身的似然请求，供比较。逐轮排除取决于第 1 轮之后的回复：下限为每种顺序的第 2 轮都返回 m；上限为之后每轮只返回一个其他选项字母。其最坏情况为第 1 轮 2 个 + 2(n − 2)，与回复无关。

| 任务 | 6c | 逐轮排除，下限 / 上限 | 逐轮排除，最坏情况 | 两阶段 | 是否问法 |
| --- | --- | --- | --- | --- | --- |
| `wu1` | 1,064 | 1,389 / 3,047 | 7,542 | 1,474 | 8,606 |
| `wu2` | 1,646 | 2,237 / 4,908 | 12,262 | 2,006 | 13,908 |
| `baker1` | 1,210 | 1,210 / 1,210 | 5,308 | 2,394 | 6,518 |
