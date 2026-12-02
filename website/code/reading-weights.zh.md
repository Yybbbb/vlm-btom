# 读法权重（消融）

模型对同一格式的有效读法等权（[组件 4–8](bayesian-inference.zh.md#per-trial)）。四项消融默认关闭，用来替换这些权重：`infer_mental_states <task> --ablations rule_check picture_agreement whole_reading_match behaviour_explanation`（可任选几项）。每项都依据已算出的逐读法记录（每份读法的 P(a ∣ m, z)、后验和 P(a ∣ z)）离线重算模型的每一行，不发关键步骤或似然请求。各项检查的请求见各自页面：[规则检查](rule-check.zh.md)、[图像一致性](picture-agreement.zh.md)、[整份读法匹配](whole-reading-match.zh.md)。

## 权重 {#weights}

| 消融 | 一份读法的权重 w | 权重方案（行前缀） |
| --- | --- | --- |
| `rule_check`（组件 2） | 取自其[规则检查](rule-check.zh.md)：共 n 个明确回答，其中 v 个为“no”（违反某条规则）。按个数 w = ε^v；按比例 w = ε^(v/n)，n = 0 时 w = 1。 | `rule_check_by_count_eps_<ε>` 与 `rule_check_by_share_eps_<ε>`，ε ∈ {0.5, 0.1, 0.01}：共六种，都来自同一组回答 |
| `picture_agreement`（组件 3） | 取自其[图像一致性](picture-agreement.zh.md)检查：共回答 n 条断言，其中 v 条为“no”（图中看不出该断言）。ε^v 或 ε^(v/n)，与规则检查相同。 | `picture_agreement_by_count_eps_<ε>` 与 `picture_agreement_by_share_eps_<ε>`：共六种 |
| `whole_reading_match`（A/B 检查） | w = P(Yes)，取自其[整份读法匹配](whole-reading-match.zh.md)：每种选项顺序内在两个字母间归一化“Yes”，再对两种顺序取平均；连续取值，不用 ε | `whole_reading_match` |
| `behaviour_explanation` | w ∝ P(a ∣ z) = Σₘ P(m) P(a ∣ m, z)，即模型在 γ = 1 时算出的该读法边际似然；连续取值，不用 ε | `behaviour_explanation` |

| 规则 | 说明 |
| --- | --- |
| 检查哪些读法 | 有环境的试次中的每份有效读法，包括没有后验的读法：其回答保留下来用于研究检查本身，不改变任何结果行。没有环境的试次没有状态也没有结果行，其读法不做检查。 |
| 重新归一化 | 在该试次中该格式既有权重又有后验的读法之间进行，按 log w 相对其最大值计算，因此最大者不会下溢。远低于最大者的读法仍可能得到小到无法表示的权重；`reading_weights.json` 将其记为 0.0。 |
| 没有结果 | 检查请求或回复失败的读法（规则检查另有：所在试次没有规则）在该消融的行中没有权重，并记为失败；绝不给中性权重。没有剩余读法的格式在这些行中没有后验。 |
| 未通过检查 | 只降低该读法的权重，不重新读图。 |
| 重算内容 | 用新权重重算：每个 γ 下各格式的后验，以及 P(a ∣ R)（P(a ∣ z) 的加权平均）；再在每个 λ 下重算 V(R) = log P(a ∣ R) − λ · C(R)、其权重和最佳格式。 |

## 结果行 {#rows}

| 结果行（`…/bayesian_per_trial_key_steps`） | 含义 |
| --- | --- |
| `<weighting>/<row>` | 用该权重方案的读法权重重算模型的每一行（`<format>`、`value_weighted_lambda_<λ>`、`best_by_value_lambda_<λ>`），例如 `picture_agreement_by_share_eps_0.1/value_weighted_lambda_0`：每种权重方案 17 行（全部消融开启时共 14 种方案）。 |

| 文件（`mental_states/`） | 内容 |
| --- | --- |
| `reading_weights.json` | 逐权重方案：按格式和试次列出每份读法重新归一化后的权重（null 表示被排除：没有结果或没有后验；0.0 表示小到无法表示），以及每个试次的价值选择（同 `value.json`）。 |
| `coverage.json` | 在 `<weighting>/bayesian_per_trial_key_steps` 下按试次列出各权重方案不可用的格式。 |
| `summary.md` | 每一行无预测的试次数。开启 `fitted_gamma` 时，这些行也各另加 `_fitted_sharpness`。 |

## 请求 {#requests}

规则检查和图像一致性检查发送思考请求，回复为 JSON，`max_tokens` = 预算 + 256。在本服务上，`max_tokens` 限制的是思考之后的回复，而不是思考与回复之和（因达到 `max_tokens` 而停止的已存回复，其补全 token 数 = 推理 token 数 + `max_tokens`），因此回复可用预算 + 256 个 token。整份读法匹配是不带思考的选项题。

全部试次的请求数，不含纠正：至多数按每个试次 15 份读法计；估计数按 2026-12-01 之前保存的运行中每个试次的平均读法数计（较早的格式设计），并假定每个试次都有环境。

| 任务 | 试次 | 每个试次的图片数 | 规则检查，每个试次 1 + 读法数：至多 / 估计 | 图像一致性，每份读法 1 个 | 整份读法匹配，每份读法 2 个 |
| --- | --- | --- | --- | --- | --- |
| `wu1` | 24 | 9–12 | 384 / 375 | 360 / 351 | 720 / 702 |
| `wu2` | 24 | 15–22 | 384 / 371 | 360 / 347 | 720 / 694 |
| `aboody1` | 19 | 1 | 304 / 302 | 285 / 283 | 570 / 566 |
| `aboody2` | 18 | 1 | 288 / 285 | 270 / 267 | 540 / 534 |
| `baker1` | 73 | 2–33 | 1,168 / 1,132 | 1,095 / 1,059 | 2,190 / 2,118 |
| 合计 | 158 | | 2,528 / 2,465 | 2,370 / 2,307 | 4,740 / 4,614 |
