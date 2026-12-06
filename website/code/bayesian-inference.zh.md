# 从行为推断评分

`run_task` 写出读法，`infer_mental_states` 在其上运行组件 4–8。两次运行使用同一模型，用任务标识替换 `<task>`。

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

推断读取 `run_task` 运行的 `ratings.json` 和 `representation/`，结果写入 `outputs/models/<model>/<task>/mental_states/`。`--ratings-file` 仅覆盖基线评分。推断使用该任务的全部试次，不分开发集和留出集；`baker2` 没有被推断的主体，不做推断。

## 组件 4–8 {#per-trial}

是否思考跟随全局开关 `VLM_THINKING`（默认关闭，[设置](../setup.zh.md)）：开启时组件 4、先验、状态分数和主模型的似然（`joint_percent`）开思考；`yes_no` 对照的选项题始终不开，因为它从第一个输出 token 读字母概率。采样参数为全局设定（temperature 0.7、top_p 0.8、top_k 20、min_p 0、presence_penalty 1.5、repetition_penalty 1.0）。

| 组件 | 谁做 | 输入与计算 |
| --- | --- | --- |
| 4 · 变量和档位 | VLM | 每个任务一次，纯文本：指导语文字（不含图片）和各题的措辞、量表与端点标签，不给图片和读法。列出主体心理状态的变量，以及每个变量互斥的档位；提示词要求变量能决定每一道题的答案，题目问到的几样东西若可能有高低之分，变量就要把它们区分开（例如列出完整的偏好排序，而不只是“最想要哪个”），并要求每个档位都是主体自己可能处于的具体状态：不为答题人的不确定加档位（如“unsure”），不描述评分怎么分布，不照抄量表标签和数字。代码只查结构：1–4 个变量，每个 2–10 个档位，组合数至多 48（文档里的任务至多需要 6 档、18 个状态），不合格时要求修改，最多 3 次。 |
| 枚举状态 | 代码 | 每个变量取一个档位，所有组合都是一个状态。 |
| 5 · 先验 | VLM + 代码 | 每个变量一个请求，只给指导语文字（不给图片和读法）：在这个实验的全部试次里、看到行为之前，主体处在每个档位的试次各占多少，每档写 1–99 的整数百分比，合计 100。代码检查每个档位恰好出现一次、每档在 1–99 之间、合计 100（±0.5），不合格就要求重写，最多 3 次；跑 3 次（重复 0、1、2，各在自己的位置上），各自归一化后取平均。状态先验 = 各变量档位概率之积，再归一化。不再读选项概率：一道题列出全部档位时，模型几乎把全部概率给了一个档位（2026-12-02 试跑）；改为写数后，各任务写出的先验都接近均匀。 |
| 状态分数 | VLM + 代码 | 每个任务一次，纯文本：给定变量和档位，VLM 说明每道题问的是哪个变量（一个，或共同决定答案的两个），并写出每个档位（两个变量时为每种组合）在该题量表上的分数。跑 3 次（重复 0、1、2，各在自己的位置上），每次不合格时要求修改，最多 3 次；代码按档位查表得到每个状态的分数，再对有效的几次取平均。 |
| 顺序检查 | 代码 | 只检查、不纠正，结果列在 `states.json` 的 `checks` 和 `diagnostics.json`（`state_score_check`）中供人工查看：`ordered_variable`（有序变量上，固定其他变量时分数既不单调升也不单调降）、`constant_question`（某题在所有状态下分数相同）、`same_top_states`（同一题组的两道题在完全相同的状态上取最高分）、`variables_differ_between_runs`、`failed_score_run`。 |
| 6 · 似然 | VLM | 联合写数似然（`joint_percent`）：每份读法一个请求，纯文本：指导语文字（不含图片）、整份读法、全部状态的清单（S1…Sn，每份读法按读法文字生成的种子打乱列出顺序）。VLM 先写出主体做了什么（`behaviour`）和本来还可以怎么做（`alternatives`），再对每个状态独立写出“若处于该状态，做出这个行为而不是替代行为”的百分比（1–99 的整数，不必加起来等于 100）。读法看不出行为时 `shows_behaviour` 为 false，该读法不参与后验（诊断 `no_behaviour_in_reading`）。代码检查每个状态恰好一次、每个 1–99，不合格最多重写 3 次；似然 = 百分比 ÷ 100。是否思考跟随全局开关（预算 3,000，输出 2,048）。`joint_percent_checks.json` 统计无行为的读法、全部状态同分的读法和恰好一个状态 ≥ 80% 的读法。 |
| 6 · 似然的其他做法 | VLM | 用 `--likelihood` 选主模型的似然，默认 `joint_percent`；选其他做法时结果写入 `mental_states_<likelihood>/`，不覆盖默认运行。其余做法都是消融：`yes_no`，每个状态、每份读法一个请求：指导语文字、整份读法和“Suppose this is true of ‹主体›: ‹状态›. If so, would ‹主体› act as described above?”，选项 Yes / No，输出 1 个 token，两种选项顺序各问一次，在两个字母之间归一化后取平均，P(Yes) 即该状态的似然；任一状态没有答案（字母不在最高对数概率中，或传输失败）时该读法没有似然；始终不开思考。`joint_percent_thinking`：始终开思考的 `joint_percent`（预算 3,000），不看全局开关；开关打开时它就是主模型本身。`verbal_levels`：原版本的五级口头等级，每份读法一次思考请求。 |
| 7 · 后验 | 代码 | 每份读法：先验 × (似然 ÷ 该读法的最大似然)^γ，再归一化。同一格式的读法等权平均，5 种格式再等权平均（`all_formats_mixed`）。主模型取 γ = 1，即标准贝叶斯（此时除以最大似然只是乘一个常数，归一化后消掉）。用真人数据挑 γ 是消融 `fitted_gamma`。 |
| 8 · 评分 | 代码 | 每道题的预测 = Σ 后验 × 状态分数；某个试次在所有格式中都没有可用读法时，每一行都用先验给出预测，保证每个试次都参与评分（诊断 `prior_fallback`）。分布题（餐车的三个信念）先减去量表最小值（低于零不超过 10⁻⁹ 的差值视为零），再除以题组总和。 |

任务的变量、档位、先验、各次状态分数、状态和检查结果存档在 `outputs/models/<model>/<task>/task_states.json`，之后同一模型、同一任务的每次运行（包括 `--trials` 子集）都读这份存档，不再请求；存档的提示词指纹与当前代码不符时拒绝运行，删除存档即重新请求。每次运行另把它复制为 `mental_states/states.json`。

| 任务 | 主体 | 似然请求数（每个试次，主模型） |
| --- | --- | --- |
| `wu1`、`wu2` | 蓝色玩家 | 每份读法一个（至多 15 份），每个至多 3 次 |
| `aboody1` | Sarah | 同上 |
| `aboody2` | 海盗 | 同上 |
| `baker1` | Harold | 同上；`yes_no` 对照为 状态数 × 读法数 × 2，例如 18 个状态时每个试次至多 540 个 |

| 结果行（`format_choice/…`） | 含义 |
| --- | --- |
| `all_formats_mixed/bayesian` | **主模型**：5 种格式等权，γ = 1（不用任何真人数据）。`summary.md` 首行，标为 main model；`ratings.json` 的 `main` 字段给出其名称，`likelihood` 字段给出所用似然。 |
| `<row>_fitted_gamma` | 仅消融 `fitted_gamma`：同一行，γ 留一拟合。 |
| `<format>/bayesian` | 单一格式的后验（对照：单张表）。 |
| `<ablation>/<row>`、`<weighting>/<row>` | 仅消融：以对照或其他读法权重重算的上述每一行。 |

缺失的部分记入 `diagnostics.json` 并留空，不作填补：`missing_likelihood`（某状态没有答案）、`zero_likelihood`、`dropped_reading`、`zero_distribution_mass`；读法权重检查另加 `no_environment`（仅规则检查）、`no_rules`、`invalid_rule_check`、`invalid_picture_agreement`、`invalid_whole_reading_match` 和四项预测检查的 `invalid_…`。`mental_states/summary.md` 对每一行按题和每个主范围给出 n、Pearson r、平均绝对误差、R²（= r²，区间取重抽 r 的平方）及无预测的试次数；`constant` 行显示为 Random (constant)（[评分](scoring.zh.md)）。Wu 另按红色玩家失败与成功分别报告 r。

## 消融 {#ablations}

每项消融默认关闭，用 `--ablations` 按名称开启；结果行与模型的行并列。

| `--ablations` | 新增结果行 | 规则与请求 |
| --- | --- | --- |
| `value_score` | `value_weighted_lambda_<λ>/…`、`best_by_value_lambda_<λ>/…` | 组件 0 的价值分数 V(R) = log P(a ∣ R) − λ · C(R)，λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}；P(a ∣ R) 为该格式各读法 Σₘ P(m) P(a ∣ m, z) 的平均，C(R) 为条目数。λ = 0 的加权行即“按先验 × 似然的总和给表加权”的对照。似然没有在各种可能的行为之间归一化，这个总和在表之间不可比，所以只作对照。不发请求。 |
| `rating_agreement` | `chosen_by_rating_agreement/…` | 先 `run_task --ablations rating_agreement`。[评分一致性选择](format-choice.zh.md#rating-agreement)：每个试次选一种格式。 |
| `equal_prior` | `equal_prior/<row>` | 状态、分数和似然不变，先验换成均匀分布。不发请求。 |
| `no_behaviour_as_prior` | `no_behaviour_as_prior/<row>` | 主似然判为看不出行为的读法（`joint_percent` 的 `shows_behaviour` 为 false）不再排除，改为各状态似然相同，后验 = 先验。用来看排除这些读法带来多少好处。不发请求。 |
| `state_scores_by_probability` | `state_scores_by_probability/<row>` | 状态分数的对照：每个状态、每道题一道选项题（指导语文字、状态和题目；高端与低端标签，两种顺序），分数 = 最低分 + (最高分 − 最低分) × P(高端)。每个任务 状态数 × 题数 × 2 个请求。有答案缺失时不出这些行。 |
| `fitted_gamma` | 每一行另加 `<row>_fitted_gamma`；`sharpness.json` | γ ∈ {1, 2, 4, 8, 16}：对每个试次，取在其余全部试次上平均拟合最好的 γ（每道题为 1 − 平均绝对误差 ÷ 量表跨度，分布题按概率；平局取较小的 γ）。不发请求。改为按 r 挑 γ 是待办。 |
| `yes_no`、`joint_percent_thinking`、`verbal_levels`（主似然不是 `joint_percent` 时另有 `joint_percent`） | `<likelihood>/<row>` | 似然的消融：除主似然以外的任一种，用其重算每一行，不改变其他组件。`yes_no` 每个状态、每份读法 2 个请求；`joint_percent_thinking` 每份读法一次思考请求（预算 3,000）；`verbal_levels` 是原版本的做法：每份读法一次思考请求（预算 3,000），列出全部状态，每个状态给五级口头等级之一（very unlikely 0.05 … very likely 0.95）。 |
| `rule_check` | 每一行另加 `rule_check_by_count_eps_<ε>/<row>` 与 `rule_check_by_share_eps_<ε>/<row>` | [规则检查](rule-check.zh.md)，组件 2。规则由该试次的环境写出：此时先为每份读法发一次关键步骤思考请求（预算 3,000），取每个试次第一份关键步骤有效的读法，按 `situation.environment` 写出主体行动前的环境。 |
| `picture_agreement`、`whole_reading_match`、四项预测检查、`behaviour_explanation` | 每一行另加 `<weighting>/<row>` | 见[读法权重](reading-weights.zh.md)。整份读法匹配即文档中的“读法权重：VLM 自检”对照。这些检查不再依赖环境，每个试次都检查。 |
