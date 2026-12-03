# 评分

| 基线 | 输入 |
| --- | --- |
| `forced_choice`（仅 VLM） | 仅 VLM 基线：全部帧和答题图片，由 `run_task --send-baseline-requests` 发送。开启评分一致性消融时，同一强迫选择另对每份有效读法的文本评分。 |
| `constant`（随机作答） | 项目说明中的分数下限，不发请求：每道题取量表中点，分布题组中 n 道题各取 1/n。摘要中标为 Random (constant)。 |

运行 `python -m vlmbtom.commands.infer_mental_states <task>` 对保存的格式读法作推断。推断摘要报告点估计和有限试次–问题对数，`metrics.json` 提供估计值及自助抽样区间。 [推断输入](bayesian-inference.zh.md)

## 测量方式 {#readouts}

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `inputs.py` | `stimulus`, `with_question`, `measure_inputs` | 为试次的全部帧（Frame 0、…）和答题图片（Question picture）加标签并配图注；文本放在答题图片之后。格式提案和读图使用相同的图片。每个试次的输入按该试次的问题评分。 |
| `forced_choice.py` | `choices`, `trial_choices`, `header`, `rate` | 对两种选项顺序取平均，将端点选择换算为评分；分布题一次给所有选项评分。`trial_choices` 给出被试所见的试次问题：餐车试次用其自身措辞，其余用任务级问题。 |
| `bayesian.py` | `prepare_in_situation`, `thinking_json`, `format_posteriors`, `posterior_answers` | 依据试次环境提出状态与先验；校验思考回复，可纠正一次（未指定时回复空间为预算 + 256）；按格式做贝叶斯更新；求期望答案。 |
| `key_steps.py` | `request_steps`, `rate`, `mixed` | 请求读法中的关键步骤，用选项对数概率给出各状态下所做动作的概率，返回按读法权重混合的后验与 P(a ∣ R)。 |
| `rule_check.py` | `check_trials` | [规则检查](rule-check.zh.md)消融（组件 2）：每个试次的规则、每份读法的 yes/no 回答，以及每份读法的 v 和 n。 |
| `picture_agreement.py` | `claims`, `check_trials` | [图像一致性](picture-agreement.zh.md)消融（组件 3）：每份读法的断言、对照图片的 yes/no 回答，以及每份读法的 v 和 n。 |
| `whole_reading_match.py` | `check_trials` | [整份读法匹配](whole-reading-match.zh.md)消融（A/B 检查）：每份读法与图片相符的 P(Yes)。 |
| `structured_predictive_check.py` | `entry_roles`, `described_state`, `prediction_prompt`, `run_trials`, `check_trials` | [结构化预测检查](predictive-check.zh.md#structured)消融（组件 3），逐步与整体前推：每份读法的预测、由此得到的断言、对照图片的 yes/no 回答，以及每份读法的 v 和 n。条目角色、状态文字和两种模式的调度与自由文本检查共用。 |
| `free_text_predictive_check.py` | `prediction_prompt`, `comparison_prompt`, `check_trials` | [自由文本预测检查](predictive-check.zh.md#free-text)消融（组件 3），逐步与整体前推：每份读法对后续图片的描述、对照图片的 yes/no 回答，以及每份读法的 v 和 n。 |
| `reweighting.py` | `answer_counts`, `check_weightings`, `match_weighting`, `behaviour_weighting`, `rule_check_combinations`, `reweighted` | 读法权重消融：权重 ε^v、ε^(v/n)、P(Yes) 或 P(a ∣ z)，以及规则检查与某项组件 3 检查的组合权重，在格式内重新归一化；再用这些权重重新混合各格式的模型。 |
| `likelihood_designs.py` | `check_kinds`, `rate` | [似然设计](bayesian-inference.zh.md#likelihood-designs)消融（组件 6c）：沿用模型的关键步骤、情境和状态，以逐轮排除、两阶段或逐个动作问是否重新给每份读法的关键步骤打分，使用模型的问题（`key_steps.step_question`）和整份读法匹配的 yes/no 计分（`whole_reading_match.yes_probability`）；后验与 P(a ∣ R) 同 `key_steps.rate`。 |

输入缺失、传输失败或选项字母不在前五个对数概率中时，答案缺失（null），记入诊断并不参与评分。

量表不同的问题从不合并。所有问题量表相同时（Wu、Aboody）给出合并范围；否则以量表一致的各题组为总览范围（餐车：1–7 的喜好与概率形式的信念）。摘要先给出总览范围及其区间，再列出各题。

## 被试比较

两个程序都不请求配对比较。按试次与问题对齐人类均值和参考预测。分布题组的评分减去量表下限，再除以组内总和。以完整试次为单位自助抽样 10,000 次，计算相关系数与平均绝对误差的区间，并通过 1,000 次被试分半估计一致性。

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `metrics.py` | `corrected_correlation`, `participant_halves`, `participant_means` | 按问题对非缺失评分取均值，再将被试分成两半以估计一致性。 |
| `scoring.py` | `score` | 用共用的试次抽样索引，在各自的有限观测上逐个比较预测与被试判断。 |
