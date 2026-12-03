# 读法权重（消融）

模型对同一格式的有效读法等权（[组件 4–8](bayesian-inference.zh.md#per-trial)）。八项消融默认关闭，用来替换这些权重：`infer_mental_states <task> --ablations rule_check picture_agreement whole_reading_match structured_predictive_check_per_step structured_predictive_check_rolled_forward free_text_predictive_check_per_step free_text_predictive_check_rolled_forward behaviour_explanation`（可任选几项；寻蛋和海盗任务拒绝四项预测检查）。每项都依据已算出的逐读法记录（每份读法的 P(a ∣ m, z)、后验和 P(a ∣ z)）离线重算模型的每一行，不发关键步骤或似然请求。规则检查与某项组件 3 检查同时开启时，另加二者的[组合](#combinations)。各项检查的请求见各自页面：[规则检查](rule-check.zh.md)、[图像一致性](picture-agreement.zh.md)、[整份读法匹配](whole-reading-match.zh.md)、[预测检查](predictive-check.zh.md)。

## 权重 {#weights}

| 消融 | 一份读法的权重 w | 权重方案（行前缀） |
| --- | --- | --- |
| `rule_check`（组件 2） | 取自其[规则检查](rule-check.zh.md)：共 n 个明确回答，其中 v 个为“no”（违反某条规则）。按个数 w = ε^v；按比例 w = ε^(v/n)，n = 0 时 w = 1。 | `rule_check_by_count_eps_<ε>` 与 `rule_check_by_share_eps_<ε>`，ε ∈ {0.5, 0.1, 0.01}：共六种，都来自同一组回答 |
| `picture_agreement`（组件 3） | 取自其[图像一致性](picture-agreement.zh.md)检查：共回答 n 条断言，其中 v 条为“no”（图中看不出该断言）。ε^v 或 ε^(v/n)，与规则检查相同。 | `picture_agreement_by_count_eps_<ε>` 与 `picture_agreement_by_share_eps_<ε>`：共六种 |
| `structured_predictive_check_per_step`、`structured_predictive_check_rolled_forward`（组件 3） | 取自其[结构化预测检查](predictive-check.zh.md#structured)：共回答 n 个预测值，其中 v 个为“no”（图中看不出该预测），逐步模式对各步求和。ε^v 或 ε^(v/n)，与规则检查相同。 | `<ablation>_by_count_eps_<ε>` 与 `<ablation>_by_share_eps_<ε>`：各六种 |
| `free_text_predictive_check_per_step`、`free_text_predictive_check_rolled_forward`（组件 3） | 取自其[自由文本预测检查](predictive-check.zh.md#free-text)：共回答 n 张被描述的图，其中 v 张为“no”（图片与其描述不符），逐步模式对各步求和。ε^v 或 ε^(v/n)，与规则检查相同。 | `<ablation>_by_count_eps_<ε>` 与 `<ablation>_by_share_eps_<ε>`：各六种 |
| `whole_reading_match`（A/B 检查） | w = P(Yes)，取自其[整份读法匹配](whole-reading-match.zh.md)：每种选项顺序内在两个字母间归一化“Yes”，再对两种顺序取平均；连续取值，不用 ε | `whole_reading_match` |
| `behaviour_explanation` | w ∝ P(a ∣ z) = Σₘ P(m) P(a ∣ m, z)，即模型在 γ = 1 时算出的该读法边际似然；连续取值，不用 ε | `behaviour_explanation` |

| 规则 | 说明 |
| --- | --- |
| 检查哪些读法 | 有环境的试次中的每份有效读法，包括没有后验的读法：其回答保留下来用于研究检查本身，不改变任何结果行。没有环境的试次没有状态也没有结果行，其读法不做检查。 |
| 重新归一化 | 在该试次中该格式既有权重又有后验的读法之间进行，按 log w 相对其最大值计算，因此最大者不会下溢。远低于最大者的读法仍可能得到小到无法表示的权重；`reading_weights.json` 将其记为 0.0。 |
| 没有结果 | 检查请求或回复失败的读法（规则检查另有：所在试次没有规则；结构化预测检查另有：读法中没有不带 `actor` 的逐图记录条目或每图一项的集合，或其格式没有带 `actor` 的条目；自由文本预测检查另有：其格式没有带 `actor` 的条目）在该消融的行中没有权重，并记为失败；绝不给中性权重。没有剩余读法的格式在这些行中没有后验。 |
| 未通过检查 | 只降低该读法的权重，不重新读图。 |
| 重算内容 | 用新权重重算：每个 γ 下各格式的后验，以及 P(a ∣ R)（P(a ∣ z) 的加权平均）；再在每个 λ 下重算 V(R) = log P(a ∣ R) − λ · C(R)、其权重和最佳格式。 |

## 组合 {#combinations}

`rule_check` 与某项组件 3 检查（`picture_agreement`、`whole_reading_match` 或四项预测检查中的任何一项）同时开启时，每份读法另得到其两个权重之积。不增加请求：两个权重都是已算出的。

| 规则 | 说明 |
| --- | --- |
| 权重 | w = w_rule · w_check（log w = log w_rule + log w_check），与[上文](#weights)相同，在该格式的读法之间重新归一化 |
| 配对 | 只配对相应的权重方案：按个数配按个数，按比例配按比例，ε 相同；每项检查六种。整份读法匹配没有计数方式也没有 ε：规则检查的六种各与 P(Yes) 相乘，共六种。 |
| 没有结果 | 任一检查没有结果的读法，在组合中没有权重。 |
| 不组合 | 行为加权；两项组件 3 检查之间。 |

| 权重方案（行前缀） | 其两个权重 |
| --- | --- |
| `rule_check_and_<check>_by_count_eps_<ε>` | `rule_check_by_count_eps_<ε>` 与 `<check>_by_count_eps_<ε>`；`<check>` 为 `picture_agreement` 或四项预测检查之一 |
| `rule_check_and_<check>_by_share_eps_<ε>` | `rule_check_by_share_eps_<ε>` 与 `<check>_by_share_eps_<ε>` |
| `rule_check_by_count_eps_<ε>_and_whole_reading_match`、`rule_check_by_share_eps_<ε>_and_whole_reading_match` | 该规则检查权重方案与 `whole_reading_match` |

| 开启的消融 | 权重方案 | 结果行（每种方案 6 行，开启 `value_score` 时 18 行；开启 `fitted_gamma` 时每行另有 `_fitted_gamma` 版本） |
| --- | --- | --- |
| 全部读法权重消融，`wu1`、`wu2`、`baker1` | 单项 38 种（规则检查 6、图像一致性 6、整份读法匹配 1、四项预测检查 24、行为加权 1）与组合 36 种（图像一致性、整份读法匹配和四项预测检查各 6）：共 74 种 | 444，含 `_fitted_gamma` 共 888（开启 `value_score` 时 2,664） |
| 寻蛋和海盗任务接受的全部读法权重消融 | 单项 14 种与组合 12 种：共 26 种 | 156，含 `_fitted_gamma` 共 312（开启 `value_score` 时 936） |

## 结果行 {#rows}

| 结果行（`…/bayesian`） | 含义 |
| --- | --- |
| `<weighting>/<row>` | 用该权重方案的读法权重重算模型的每一行（`all_formats_mixed`、`<format>`，开启 `value_score` 时另含价值行），例如 `picture_agreement_by_share_eps_0.1/all_formats_mixed`：每种权重方案 6 行（开启 `value_score` 时 18 行）（全部消融开启时共 74 种方案；寻蛋和海盗任务拒绝预测检查，至多 26 种；见[组合](#combinations)）。 |

| 文件（`mental_states/`） | 内容 |
| --- | --- |
| `reading_weights.json` | 逐权重方案：按格式和试次列出每份读法重新归一化后的权重（null 表示被排除：没有结果或没有后验；0.0 表示小到无法表示），以及每个试次的价值选择（同 `value.json`）。 |
| `coverage.json` | 在 `<weighting>/bayesian` 下按试次列出各权重方案不可用的格式。 |
| `summary.md` | 每一行无预测的试次数；开启 `fitted_gamma` 时每一行另有其 `_fitted_gamma` 版本。 |

## 请求 {#requests}

规则检查、图像一致性检查和各预测检查的比较请求发送思考请求，回复为 JSON，`max_tokens` = 预算 + 256；各预测检查的预测请求发送 `max_tokens` 12,000（[设置](predictive-check.zh.md#settings)）。在本服务上，`max_tokens` 限制的是思考之后的回复，而不是思考与回复之和（因达到 `max_tokens` 而停止的已存回复，其补全 token 数 = 推理 token 数 + `max_tokens`），因此回复可用预算 + 256 个 token（预测请求为 12,000）。整份读法匹配是不带思考的选项题。

全部试次的请求数，不含纠正：至多数按每个试次 15 份读法计；估计数按 2026-12-01 之前保存的运行中每个试次的平均读法数计（较早的格式设计），并假定每个试次都有环境（预测检查另假定每份读法都可检查、每一步都有断言，自由文本则每一步都比较）。结构化与自由文本预测检查在每种模式下请求数相同。预测检查的输入 token 和每个试次的请求数见[请求数与输入 token](predictive-check.zh.md#cost)。

| 任务 | 试次 | 每个试次的图片数 | 规则检查，每个试次 1 + 读法数：至多 / 估计 | 图像一致性，每份读法 1 个 | 整份读法匹配，每份读法 2 个 | 每项逐步预测检查，每步每份读法 2 个 | 每项整体前推预测检查，每份读法 2 个 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wu1` | 24 | 9–12 | 384 / 375 | 360 / 351 | 720 / 702 | 7,140 / 6,962 | 720 / 702 |
| `wu2` | 24 | 15–22 | 384 / 371 | 360 / 347 | 720 / 694 | 14,130 / 13,620 | 720 / 694 |
| `aboody1` | 19 | 1 | 304 / 302 | 285 / 283 | 570 / 566 | 拒绝 | 拒绝 |
| `aboody2` | 18 | 1 | 288 / 285 | 270 / 267 | 540 / 534 | 拒绝 | 拒绝 |
| `baker1` | 73 | 2–33 | 1,168 / 1,132 | 1,095 / 1,059 | 2,190 / 2,118 | 28,080 / 27,157 | 2,190 / 2,118 |
| 合计 | 158 | | 2,528 / 2,465 | 2,370 / 2,307 | 4,740 / 4,614 | 49,350 / 47,739 | 3,630 / 3,514 |
