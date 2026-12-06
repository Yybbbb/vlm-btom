# 组件 0–3 的消融

主模型将 5 种格式等权混合，并对同一格式的有效读法等权（[组件 4–8](bayesian-inference.zh.md#per-trial)）。组件 0–3 的消融替换其中一项，在主模型已保存的推断上运行，即在 `run_task` 和 `infer_mental_states` 之后：

```sh
uv run --no-sync python -m vlmbtom.commands.run_ablations_0_3 [<task> ...] --ablations <ablation> ...
```

任务默认为主模型的五个（`wu1`、`wu2`、`aboody1`、`aboody2`、`baker1`）；`--ablations` 默认为 `value_score behaviour_explanation`，二者不发请求。`--run NAME` 指定运行名（见[续跑](../experiments.zh.md#resume-a-crashed-run)）。是否思考跟随 `VLM_THINKING`，它也决定读取哪一个主模型（`outputs/models/<model>[-thinking]/<task>/mental_states/`，只读不写）。代码在 `src/vlmbtom/ablations_0_3/`。

| `--ablations` | 组件 | 替换的内容 | 结果行 | 请求 |
| --- | --- | --- | --- | --- |
| `value_score` | 0 | 各格式的等权混合 | `value_weighted_lambda_<λ>`、`best_by_value_lambda_<λ>`：共 12 行（[格式选择](#format-choice)） | 无 |
| `rating_agreement` | 0 | 各格式的等权混合 | `chosen_by_rating_agreement` | 此处无；须先运行 `run_task --ablations rating_agreement` |
| `rule_check` | 2 | 读法的等权 | 6 行（[权重](#weights)） | 每份读法一次关键步骤请求，每个试次一次规则请求，每份读法一次检查请求（[规则检查](rule-check.zh.md)） |
| `picture_agreement` | 3 | 读法的等权 | 6 行 | 每份有断言的读法一个（[图像一致性](picture-agreement.zh.md)） |
| `whole_reading_match` | 3 | 读法的等权 | 1 行 | 每份读法两个（[整份读法匹配](whole-reading-match.zh.md)） |
| `behaviour_explanation` | | 读法的等权 | 1 行 | 无 |
| `render_and_compare_one_request`、`render_and_compare_grouped` | 3 | 读法的等权 | 各 18 行（[渲染比对](render-and-compare.zh.md#rows)） | 无；须先运行 `run_scene_translation` |
| `rule_check` 与 `picture_agreement`、`whole_reading_match` 或 `render_and_compare_<mode>` 同时运行 | 2 与 3 | 读法的等权 | 每一对 6 行，渲染比对为 12 行（[组合](#combinations)） | 两项检查之外不另发 |

每一行都是主模型的行（`all_formats_mixed`，γ = 1），用主模型自己的代码，从主模型已保存的组件 6 记录、状态和先验重算，只改变该消融替换的内容；在任何格式中都没有可用读法的试次按先验预测（`prior_fallback`），与主模型相同。随后每一行都与主模型比较（[结果行与输出](#rows)）。

## 格式选择（组件 0） {#format-choice}

| 消融 | 结果行 | 规则 |
| --- | --- | --- |
| `value_score` | `value_weighted_lambda_<λ>`、`best_by_value_lambda_<λ>`，λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1} | 组件 0 的价值分数 V(R) = log P(a ∣ R) − λ · C(R)：P(a ∣ R) 为该格式各读法在 γ = 1 时 Σₘ P(m) P(a ∣ m, z) 的平均，取自主模型的似然记录；C(R) 为该格式的条目数。`value_weighted` 按重新归一化的 exp(V(R)) 给各格式加权；`best_by_value` 取 V(R) 最高的格式，平局取条目较少者，再按名称。λ = 0 的加权行即“按先验 × 似然的总和给表加权”的对照。似然没有在各种可能的行为之间归一化，这个总和在表之间不可比，所以只作对照。 |
| `rating_agreement` | `chosen_by_rating_agreement` | `run_task` 的[评分一致性选择](format-choice.zh.md#rating-agreement)为该试次选出的格式；该行即该格式的后验。没有选出格式、或所选格式没有后验的试次没有预测。 |

## 权重（组件 2–3） {#weights}

| 消融 | 一份读法的权重 w | 权重方案（行名） |
| --- | --- | --- |
| `rule_check`（组件 2） | 取自其[规则检查](rule-check.zh.md)：共 n 个明确回答，其中 v 个为“no”（违反某条规则）。按个数 w = ε^v；按比例 w = ε^(v/n)，n = 0 时 w = 1。 | `rule_check_by_count_eps_<ε>` 与 `rule_check_by_share_eps_<ε>`，ε ∈ {0.5, 0.1, 0.01}：共六种，都来自同一组回答 |
| `picture_agreement`（组件 3） | 取自其[图像一致性](picture-agreement.zh.md)检查：共回答 n 条断言，其中 v 条为“no”（图中看不出该断言）。ε^v 或 ε^(v/n)，与规则检查相同。 | `picture_agreement_by_count_eps_<ε>` 与 `picture_agreement_by_share_eps_<ε>`：共六种 |
| `whole_reading_match`（A/B 检查，组件 3） | w = P(Yes)，取自其[整份读法匹配](whole-reading-match.zh.md)：每种选项顺序内在两个字母间归一化“Yes”，再对两种顺序取平均；连续取值，不用 ε | `whole_reading_match` |
| `behaviour_explanation` | w ∝ P(a ∣ z) = Σₘ P(m) P(a ∣ m, z)，即主模型记录中该读法在 γ = 1 时的边际似然；连续取值，不用 ε | `behaviour_explanation` |
| `render_and_compare_<mode>`（组件 3） | 取决于该读法的[翻译场景](scene-translation.zh.md)与试次的吻合程度：其绘图与图片比较，或其场景与其他格式读法的共识或真实场景比较；exp(−(e − e_min) / (τ · s))、排名或只取最佳（[渲染比对](render-and-compare.zh.md)） | `render_and_compare_<mode>_<design>`：每种模式十八种 |

| 规则 | 说明 |
| --- | --- |
| 检查哪些读法 | 主模型所用 `run_task` 运行中的每份有效读法，包括没有后验的读法：其回答保留下来用于研究检查本身，不改变任何结果行。图像一致性和整份读法匹配检查每个试次；规则检查检查每个有环境的试次。 |
| 重新归一化 | 在该试次中该格式既有权重又有后验的读法之间进行，按 log w 相对其最大值计算，因此最大者不会下溢。远低于最大者的读法仍可能得到小到无法表示的权重；`reading_weights.json` 将其记为 0.0。 |
| 没有结果 | 检查请求或回复失败的读法（规则检查另有：所在试次没有规则）在该消融的行中没有权重，并记为失败；绝不给中性权重。没有剩余读法的格式在这些行中没有后验。 |
| 未通过检查 | 只降低该读法的权重，不重新读图。 |
| 重算内容 | 用新权重重算：γ = 1 时各格式的后验，再将 5 种格式等权混合，与主模型相同。 |

## 组合 {#combinations}

`rule_check` 与某项组件 3 检查（`picture_agreement`、`whole_reading_match` 或 `render_and_compare_<mode>`）在同一次调用中运行时，每份读法另得到其两个权重之积。不增加请求：两个权重都是已算出的。

| 规则 | 说明 |
| --- | --- |
| 权重 | w = w_rule · w_check（log w = log w_rule + log w_check），与[上文](#weights)相同，在该格式的读法之间重新归一化 |
| 配对 | 只配对相应的权重方案：按个数配按个数，按比例配按比例，ε 相同；共六种。整份读法匹配没有计数方式也没有 ε：规则检查的六种各与 P(Yes) 相乘，共六种。渲染比对：规则检查的六种各与其 `pictures` 行和 `scenes` 行相乘，每种模式十二种。 |
| 没有结果 | 任一检查没有结果的读法，在组合中没有权重。 |
| 不组合 | 行为加权；各项组件 3 检查之间；渲染比对的其他行。 |

| 权重方案（行名） | 其两个权重 |
| --- | --- |
| `rule_check_and_picture_agreement_by_count_eps_<ε>`、`rule_check_and_picture_agreement_by_share_eps_<ε>` | `rule_check_by_count_eps_<ε>` 与 `picture_agreement_by_count_eps_<ε>`；按比例同理 |
| `rule_check_by_count_eps_<ε>_and_whole_reading_match`、`rule_check_by_share_eps_<ε>_and_whole_reading_match` | 该规则检查权重方案与 `whole_reading_match` |
| `rule_check_<counting>_eps_<ε>_and_render_and_compare_<mode>_pictures`、`..._scenes` | 该规则检查权重方案与 `render_and_compare_<mode>_pictures`（或 `_scenes`） |

全部读法权重消融一起运行（含两种翻译模式）时，共有 86 个读法权重行：单项 50 种（规则检查 6、图像一致性 6、整份读法匹配 1、行为加权 1、渲染比对每种模式 18）与组合 36 种（图像一致性与整份读法匹配各 6，渲染比对每种模式 12）。

## 结果行与输出 {#rows}

| 结果行 | 含义 |
| --- | --- |
| `main_model` | 主模型已保存的行（`format_choice/all_formats_mixed/bayesian`），每项比较的参照。 |
| `<weighting>` | 用该权重方案的读法权重重算的主模型行，例如 `picture_agreement_by_share_eps_0.1`。 |
| `value_weighted_lambda_<λ>`、`best_by_value_lambda_<λ>`、`chosen_by_rating_agreement` | 按[上文](#format-choice)合并或选择格式后的主模型行。 |

每一行都按主模型的方式评分（[评分](scoring.zh.md)）：按题和每个主范围给出 n、Pearson r、平均绝对误差和 R²（= r²），95% 区间来自对试次的 10,000 次重抽（种子 0）；Wu 另按红色玩家失败与成功分别报告 r。每一行另有与主模型在同一组重抽上的配对差值，即该行减主模型，因此 Δr 为正或 ΔMAE 为负，就是该消融带来的提升。若某项消融的全部行都已由之前的运行保存，则与本次运行的行一起重新评分。

| 文件（`outputs/models/<model>[-thinking]/<task>/ablations_0_3/`） | 内容 |
| --- | --- |
| `<row>/ratings.json` | 该行：试次 ID 以及逐试次一个答案字典（或 null）。 |
| `rule_check/checks.json`、`picture_agreement/checks.json`、`whole_reading_match/checks.json` | 该检查的记录，见各自页面。 |
| `rule_check/environments.json` | 每个试次的环境（没有环境时为 null）。 |
| `render_and_compare_<mode>/checks.json`、`errors.json`、`counts.json` | 每份读法的绘图、度量和逐叶结果；每一行的误差；每一行能加权和不能加权的读法数（按原因）（[渲染比对](render-and-compare.zh.md#outputs)）。 |
| `<ablation>/reading_weights.json` | 读法权重消融，以及 `rule_check_and_picture_agreement/`、`rule_check_and_whole_reading_match/` 和 `rule_check_and_render_and_compare_<mode>/` 下的组合：逐权重方案，按格式和试次列出每份读法重新归一化后的权重（null 表示被排除：没有结果或没有后验；0.0 表示小到无法表示）。 |
| `value_score/value.json` | 逐试次逐格式记录 P(a ∣ R)、条目数 C(R)，以及每个 λ 下的价值 V(R)、重新归一化的 exp(V(R)) 和最佳格式。 |
| `rating_agreement/choices.json` | 每个试次选出的格式（未选出时为 null）。 |
| `summary.md`、`summary.json` | 每一行的评分，以及每一行与主模型的配对差值。 |
| `metrics.json`、`references.json`、`split_half.json` | 与主模型相同（[评分](scoring.zh.md)）。 |
| `diagnostics.json` | 失败记录：`no_environment`（规则检查）、`no_rules`、`invalid_rule_check`、`invalid_picture_agreement`、`invalid_whole_reading_match`、`undrawable_translated_scene`、`no_rating_agreement_choice`、`rating_agreement_choice_not_inferred`、`prior_fallback`、`zero_distribution_mass`。 |

`outputs/models/<model>[-thinking]/ablations_0_3.md` 列出每个任务的配对差值及两行各自的 r 与 MAE。

`--pilot N`（仅用于 `rule_check`、`picture_agreement`、`whole_reading_match` 和 `render_and_compare_<mode>`）只问每个任务的前 N 个试次，将各检查的输出和 `diagnostics.json` 写入 `<task>/ablations_0_3/pilot/<ablation>/`，打印每项检查回答了多少份读法，不评分；正式运行给出试跑的 `--run` 即可复用其已存回复。渲染比对的试跑不发请求，比对的是场景翻译试跑的翻译。

## 请求 {#requests}

关键步骤、规则检查和图像一致性检查不论 `VLM_THINKING` 如何都始终思考，回复为 JSON，`max_tokens` 为 131,072（`MAX_OUTPUT_TOKENS`，服务的上限），思考预算为主模型的取值：关键步骤 3,000，规则检查和图像一致性 8,000。在本服务上，`max_tokens` 限制的是思考之后的回复，而不是思考与回复之和（2026-12-06 探测）。整份读法匹配是选项题：它从第一个输出 token 读答案字母，因此不能思考。

全部试次的请求数，不含纠正：至多数按每个试次 15 份读法计；估计数按 2026-12-01 之前保存的运行中每个试次的平均读法数计（较早的格式设计），并假定每个试次都有环境。

| 任务 | 试次 | 每个试次的图片数 | 规则检查：关键步骤每份读法 1 个，规则每个试次 1 个，检查每份读法 1 个：至多 / 估计 | 图像一致性，每份读法 1 个 | 整份读法匹配，每份读法 2 个 |
| --- | --- | --- | --- | --- | --- |
| `wu1` | 24 | 9–12 | 744 / 726 | 360 / 351 | 720 / 702 |
| `wu2` | 24 | 15–22 | 744 / 718 | 360 / 347 | 720 / 694 |
| `aboody1` | 19 | 1 | 589 / 585 | 285 / 283 | 570 / 566 |
| `aboody2` | 18 | 1 | 558 / 552 | 270 / 267 | 540 / 534 |
| `baker1` | 73 | 2–33 | 2,263 / 2,191 | 1,095 / 1,059 | 2,190 / 2,118 |
| 合计 | 158 | | 4,898 / 4,772 | 2,370 / 2,307 | 4,740 / 4,614 |
