# 运行实验

## 转换数据集

转换被试材料前请按[环境配置](setup.zh.md)安装依赖。

```bash
uv run --no-sync python -m vlmbtom.commands.build_aboody_tasks
uv run --no-sync python -m vlmbtom.commands.build_baker_tasks
```

转换后的文件保存蛋场、海盗和餐车任务的指令文字与图片，以及每个餐车试次的问题，与请求发送的内容一致；Wu 直接读取其原始材料。构建程序有改动时须重新转换。

[任务与数据](code/tasks.zh.md)

## 首次运行

转换后以同一模型依次执行。每个命令都使用各任务的全部试次，结果写入 `outputs/models/<model>/<task>/`。`run_task` 发送仅 VLM 基线、格式提案和读图请求；`infer_mental_states` 在这些读法上运行组件 4–8。

```sh
set -e
cmd() { module=$1; shift; uv run --no-sync python -m "vlmbtom.commands.$module" "$@"; }
for task in wu1 wu2 aboody1 aboody2 baker1; do
  cmd run_task "$task" --send-baseline-requests
  cmd infer_mental_states "$task"
done
```

[消融](code/bayesian-inference.zh.md#ablations)默认关闭。如需加入，给 `run_task` 加 `--ablations rating_agreement`，给 `infer_mental_states` 加 `--ablations value_score rating_agreement equal_prior no_behaviour_as_prior state_scores_by_probability yes_no joint_percent_thinking verbal_levels fitted_gamma rule_check picture_agreement whole_reading_match structured_predictive_check_per_step structured_predictive_check_rolled_forward free_text_predictive_check_per_step free_text_predictive_check_rolled_forward behaviour_explanation`（可任选其中几项）；`state_scores_by_probability` 每个任务发 状态数 × 题数 × 2 个请求，`yes_no` 每个状态、每份读法发两个请求，`joint_percent_thinking` 与 `verbal_levels` 每份读法发一个思考请求（`--likelihood <做法>` 把另一种做法设为主模型的似然，结果写入 `mental_states_<做法>/`），`fitted_gamma` 不发请求；每个试次中，`rule_check` 先为每份读法发一个关键步骤思考请求，再发 1 + 读法数个思考请求，`picture_agreement` 每份读法发一个思考请求，`whole_reading_match` 每份读法发两个请求（一道选项题的两种顺序），`structured_predictive_check_per_step` 与 `free_text_predictive_check_per_step` 各自每步每份读法发两个思考请求，`structured_predictive_check_rolled_forward` 与 `free_text_predictive_check_rolled_forward` 各自每份读法发两个（预测与比较；寻蛋和海盗任务拒绝这几项），其余不发请求。开启 `rule_check` 时，另加它与每项已开启的组件 3 检查的组合结果行，不发请求（[组合](code/reading-weights.zh.md#combinations)）。逐步预测检查用于配合 `--trials` 的小规模运行（[每个试次的请求数](code/predictive-check.zh.md#per-trial)）。主模型取 γ = 1；`fitted_gamma` 为每一行另加在全部试次上逐试次留一拟合 γ 的版本。

固定读图器是单独的命令，模型不使用它们：对 `wu1`、`wu2`、`aboody1`、`aboody2`、`baker1` 或 `baker2` 运行 `cmd read_scenes "$task"`。

试运行时给两个命令相同的 `--trials ID ...`，推断随后读取 `run_task` 为这些试次写入的结果。

## 已保存的运行文件



| 共享文件夹中的文件 | 本地仓库中的位置 |
| --- | --- |
| `README.md` | 共享文件夹说明 |
| `models/<model>/<task>/` | `outputs/models/<model>/<task>/` |

回复缓存 `.cache/vlm_replies.sqlite`（`VLM_CACHE`）保存在本地，只用于续跑崩溃的运行；引入运行名（`--run`）之前存入的回复不会被读到。它从不回答另一次运行或另一个位置的提问，也没有命令重放已存回复。

## 续跑崩溃的运行 {#resume-a-crashed-run}

| 步骤 | 说明 |
| --- | --- |
| 开始 | `read_scenes`、`run_task` 和 `infer_mental_states` 接受 `--run NAME`，默认按日期、时间和进程号新起一个名字（`YYYY-MM-DD-HHMMSS-<pid>`），因此同一秒启动的两个命令不会共用一次运行。命令开始时打印 `Run NAME. To resume it after a crash, run the same command again with --run NAME`，不打印设置行（模型、主机或输出目录），并在输出目录保存记有该名字的 `run.json`。`check_api` 不接受 `--run`，打印其设置行 `model=… host=… output=none`（模型、主机和输出）。 |
| 续跑 | 以相同的命令、任务和选项加 `--run NAME` 再次运行。已回答的提问取已存回复；其余提问都会发送，包括所有传输尝试均失败的请求。 |
| 重新发送 | 另一个运行名、另一个位置，或某位置上内容有变的请求。 |

```sh
uv run --no-sync python -m vlmbtom.commands.run_task aboody2 --send-baseline-requests --run 2026-12-02-153012-48213
```

仅 VLM 基线来自 `run_task --send-baseline-requests` 或已保存的评分文件（`infer_mental_states --ratings-file`），从不来自已存回复。

## 输出文件

转换的任务位于 `outputs/tasks/<task>/`。下表以 `outputs/models/<model>/<task>/` 为基准。`run_task` 带 `--trials` 时将全部输出放入 `subsets/<所选试次的哈希值>/`；推断带 `--trials` 时读取该子集，并在其输出目录下单独保存。发送请求的命令还在其输出目录保存记有运行名的 `run.json`：`read_scenes` 为 `reading/`，`run_task` 为任务目录（或其子集目录，在核对试次标识之后保存），推断为 `mental_states/`（或其子集目录，在核对消融、试次标识、已存读法和评分文件之后保存）。之后在同一输出目录中的运行会覆盖 `run.json`。

### 固定读图器：Aboody 和 Baker

| 路径 | 内容 |
| --- | --- |
| `reading/<reader>/<id>.json` | 所选场景及依据。餐厅保存细化证据，省略初始候选。场景为空时，`failure` 保存原因。海盗记录还含网格。 |
| `reading/accuracy/<reader>.json` | 逐试次与参考场景或独立像素测量的比较。 |
| `reading/diagnostics.json` | 读图 token 总量、重试次数、缺失选项名，以及 `rejected_readings`：被读图器或任务规则拒绝的试次及原因。 |

### 固定读图器：Wu

| 路径 | 内容 |
| --- | --- |
| `reading/episodes.json`, `reading/summary.json` | 记录所选几何、逐帧面板读数；通过 `failures` 和 `no_scene_reason` 查找淘汰原因。摘要统计试次与失败数。 |
| `reading/reading_log.jsonl` | 请求事件保存参数、回复、缓存命中（仅续跑时为真）与耗时。随后单独的选项评分事件记录 `option_mass`、`covered`。选择与失败事件记录决策和原因。 |

### Wu 像素核查

| 路径 | 内容 |
| --- | --- |
| `pixel_check.json`, `authored_pixel_check.json` | 各字段的像素一致数及差异记录，作者场景的比较仅适用于 `wu1`。 |

### 直接评分程序

| 路径 | 内容 |
| --- | --- |
| `texts.json` | 任务指令、问题、可选题组、Wu 的屏幕措辞，以及基线所问的每个餐车试次自身的问题（`trial_questions`）。 |
| `representation/format_choice.json` | 每种格式的读图次数、试次标识、通过的格式与提案尝试。 |
| `representation/format_choice/<form>.json`, `representation/format_choice_quality.json` | 按格式保存逐试次读法的错误、记录和文本（评分一致性消融时另含每份读法的评分），并汇总质量与覆盖率。 |
| `representation/format_choice_rating_agreement.json` | 仅评分一致性消融。逐试次记录各格式的平均评分、参照及其来源、各格式的有用性、成本和取值，以及所选格式。 |
| `ratings.json`, `diagnostics.json`, `summary.md` | 试次标识与仅 VLM 序列 `frames/forced_choice`、失败及客户端用量（含按原因统计的传输失败），以及其评分结果。标量评分沿用被试量表，分布题的评分为概率。 |

### 心理状态推断

| 路径 | 内容 |
| --- | --- |
| `mental_states/states.json` | 逐试次列出环境描述、其来源读法、从中略去的名称，以及带先验和答案的状态。 |
| `mental_states/likelihoods.json` | 逐格式逐试次保存每份读法各状态的似然（`joint_percent` 另有行为、替代行为、状态顺序和出错记录）与后验，以及该格式的后验和 P(a ∣ R)。`mental_states/states.json`：该任务的变量、档位、先验、状态分数和顺序检查（`task_states.json` 的副本）。 |
| `mental_states/value.json` | 逐试次逐格式记录 P(a ∣ R)、条目数 C(R)，以及每个 λ 下的价值 V(R)、重新归一化的 exp(V(R)) 和最佳格式。 |
| `mental_states/{ratings,coverage,diagnostics}.json` | 按试次排列的预测（`frames/forced_choice` 复制自 `run_task`）、各试次缺失的格式，以及失败细节（`failures`）与客户端按原因统计的传输失败（`requests`）。 |
| `mental_states/sharpness.json` | 仅在 `fitted_gamma` 时：按试次列出每个 `…_fitted_gamma` 行拟合的 γ。 |
| `mental_states/rule_check.json` | 仅 `rule_check` 消融。逐试次记录规则，并按格式列出每份读法的 yes/no 回答及 v（“no”的个数）和 n，或没有回答的原因。 |
| `mental_states/picture_agreement.json` | 仅 `picture_agreement` 消融。逐试次按格式列出每份读法的断言和 yes/no 回答及 v（“no”的个数）和 n，或没有回答的原因。 |
| `mental_states/whole_reading_match.json` | 仅 `whole_reading_match` 消融。逐试次按格式列出每份读法的 P(Yes)，或没有结果的原因。 |
| `mental_states/structured_predictive_check_{per_step,rolled_forward}.json` | 仅结构化预测检查消融，各一个文件。逐试次按格式列出每份读法的预测、断言和 yes/no 回答（逐步模式按步列出）及 v（“no”的个数）和 n，或没有结果的原因。 |
| `mental_states/free_text_predictive_check_{per_step,rolled_forward}.json` | 仅自由文本预测检查消融，各一个文件。逐试次按格式列出每份读法的描述和 yes/no 回答（逐步模式按步列出）及 v（“no”的个数）和 n，或没有结果的原因。 |
| `mental_states/reading_weights.json` | 仅读法权重消融（`rule_check`、`picture_agreement`、`whole_reading_match`、`structured_predictive_check_per_step`、`structured_predictive_check_rolled_forward`、`free_text_predictive_check_per_step`、`free_text_predictive_check_rolled_forward`、`behaviour_explanation`）及规则检查的组合。逐权重方案按格式和试次列出每份读法重新归一化后的权重，以及与 `value.json` 相同的价值选择。 |
| `mental_states/summary.md`, `mental_states/summary.json` | 点估计、有限试次–问题对数、缺失预测及 Wu 结局分层。 |

### 两种评分流程共用的评估程序

| 路径 | 内容 |
| --- | --- |
| `references.json` | 与待评估评分同目录，含对齐的试次标识、问题标签、被试均值与 `constant` 行，即项目说明中的分数下限，摘要中标为 Random (constant)。 |
| `metrics.json` | 逐题、分组的 Pearson r、MAE 和试次自助抽样区间，仅当所有问题量表相同时给出合并结果。 |
| `split_half.json` | 被试分半一致性、区间、MAE 和校正信度。 |

读图裁图及标注位于 `reading/pictures/<id>/`。`run_task` 有效性检查写入提案、读图、质量记录以及按格式统计无有效读图试次数的摘要，跳过基线、参考值、指标和分半。缺失答案在 `ratings.json` 中为 null，同名序列在各文件中含义相同。分布题预测为概率。

## 命令参数

命令前缀为 `uv run --no-sync python -m vlmbtom.commands.<command>`。所有命令支持 `-h/--help`，开关默认关闭，任务名为必填位置参数。

| 命令 | 选项和默认值 |
| --- | --- |
| `check_api` | 无需任务名，仅支持帮助选项，不接受 `--run`。其探测请求不读写回复缓存记录。 |
| `build_aboody_tasks` | 默认转换两个实验；指定 `--check-pictures` 时改为将已转换的每张蛋场图片与其场景核对。 |
| `build_baker_tasks` | 构建两个任务。内部选项 `--read-mat` 在 data-build 依赖环境内执行转换。 |
| `read_scenes TASK` | 固定读图器，与模型无关。可用 `wu1`、`wu2`、`aboody1`、`aboody2`、`baker1`、`baker2`。`--run NAME` 指定运行名（见[续跑](#resume-a-crashed-run)）。 |
| `run_task TASK` | `--run NAME` 指定运行名。`--send-baseline-requests` 发送仅 VLM 基线请求，未加 `--validity-only` 或 `--skip-baseline` 时必须给出；`--skip-baseline` 不问基线。`--trials ID ...` 选取已知试次，默认全部试次。`--validity-only` 要求 `--trials`，仅运行提案与读图。`--ablations rating_agreement` 另对读法评分并保存评分一致性选择。 |
| `infer_mental_states TASK` | 不适用于 `baker2`。`--candidates` 可传 positions、grid、scene_graph、predicates、everything 中一项或多项，默认全部。`--ablations` 可传 value_score、rating_agreement、equal_prior、no_behaviour_as_prior、state_scores_by_probability、fitted_gamma、yes_no、joint_percent、joint_percent_thinking、verbal_levels、rule_check、picture_agreement、whole_reading_match、structured_predictive_check_per_step、structured_predictive_check_rolled_forward、free_text_predictive_check_per_step、free_text_predictive_check_rolled_forward、behaviour_explanation 中一项或多项，默认不传（`aboody1` 和 `aboody2` 拒绝四项预测检查）。`--likelihood` 选主模型的似然（默认 joint_percent；选其他做法时写入 `mental_states_<做法>`）。`--run NAME` 指定运行名。`--trials ID ...` 限定已知试次，并读取对应的 `run_task --trials` 子集。`--output-dir` 默认为运行目录下的 `mental_states`。`--ratings-file` 默认读取该运行的 `ratings.json`。 |

`run_task` 接受全部六个任务名。
