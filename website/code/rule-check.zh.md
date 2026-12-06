# 规则检查（组件 2）

消融 `rule_check`（[读法权重](reading-weights.zh.md#weights)），由 `run_ablations_0_3` 在主模型已保存的读法上运行（`src/vlmbtom/ablations_0_3/rule_check.py`）。先为每份读法询问关键步骤，以构建每个试次的环境（[环境](#environment)）。回答为思考后明确给出的“yes”或“no”；不做字母概率版本。

| 请求 | 输入 | 要求 | 有效回复 |
| --- | --- | --- | --- |
| 规则，每个试次一次 | 指导语文字（不含图片）和该试次的环境（主体行动前的读法，取自第一份关键步骤有效的读法；[环境](#environment)） | 写出该任务的物理规则，每条是一个问题，遵守时答“yes”、违反时答“no”，且凭文字描述即可回答。多图：从一张图到下一张图的每一步都须遵守的规则，例如一步能移动多远、什么东西不能穿过。单图：该图须遵守的规则，例如东西能在哪里、什么不能重叠。`{"rules":["..."]}` | 1–10 条互不相同的非空文本 |
| 检查，每份读法一次 | 纯文本，不含指导语：整份读法（每个对象及其识别线索、坐标系、每个条目的取值和定义，与关键步骤请求中所示相同；不是去除事后信息的情境文本）和编号的规则 | 多图：每一步（从图 t 到图 t + 1）逐条回答，`{"steps":[{"from":0,"to":1,"answers":["..."]}]}`。单图（蛋场、海盗）：每条回答一次，`{"answers":["..."]}`。取值为 undetermined 的条目不算违反任何规则。 | 每步一项、按顺序、`from` 与 `to` 正确；每条规则一个回答，只能是 `yes` 或 `no` |

| 设置 | 取值 |
| --- | --- |
| 思考 | 两种请求都始终思考，预算 262,144（`RULE_CHECK_THINKING_BUDGET`），`max_tokens` 131,072（`MAX_OUTPUT_TOKENS`），均为服务的上限（[请求](reading-weights.zh.md#requests)）。JSON 回复；回复无效时可纠正一次，与关键步骤相同。传输失败不纠正。 |
| 检查哪些读法 | 有环境的试次中的每份有效读法（[读法权重](reading-weights.zh.md#weights)）。 |
| 每个试次的请求数 | 每份读法一次关键步骤请求，再加 1 + 读法数（至多 15 + 1 + 15），每个至多纠正一次。没有环境的试次不发规则和检查请求。各任务合计见[请求](reading-weights.zh.md#requests)。 |
| `ablations_0_3/rule_check/checks.json` | 逐试次：规则，或 null 及原因；按格式列出每份读法的回答、v 和 n，或没有回答的原因。 |
| `ablations_0_3/rule_check/environments.json` | 每个试次的环境，或 null。 |
| `ablations_0_3/diagnostics.json` | `no_environment`（没有关键步骤有效的读法）、`no_rules`（试次没有环境，或规则回复纠正后仍无效、或传输失败）和 `invalid_rule_check`（某份读法的检查）。 |

## 环境 {#environment}

| 步骤 | 规则 |
| --- | --- |
| 关键步骤，每份读法一次 | 一次纯文本思考请求（预算 262,144，`max_tokens` 131,072，均为服务的上限；至多纠正一次；`ablations_0_3/key_steps.py`）：指导语文字（不含图片）、该读法、任务的动作列表和图片编号。回复：至多三个步骤（单图任务为一个，在图 0），每个给出该动作首次出现的图片、所做的动作以及当时可行的其他动作，均取自任务的列表；以及 `reveals_action`，即其识别线索、定义或取值显示了某个动作或其改变的对象与条目。名称须在格式中存在。 |
| 环境 | 取该试次第一份关键步骤回复有效的读法，按 everything、predicates、scene_graph、positions、grid 的顺序：主体行动前的读法（`situation.environment`），去掉其回复在 `reveals_action` 中列出的对象与条目。没有这样的读法的试次没有环境。 |
