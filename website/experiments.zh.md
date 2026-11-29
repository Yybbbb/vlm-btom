# 运行实验

## 转换数据集

转换被试材料前请按[环境配置](setup.zh.md)安装依赖。

```bash
uv run --no-sync python -m vlmbtom.commands.build_aboody_tasks
uv run --no-sync python -m vlmbtom.commands.build_baker_tasks
```

[开发集划分与留出访问](code/tasks.zh.md)

## 首次运行

转换后以同一模型依次执行。仅运行主模型用 `designs=format_choice`，同时比较两种设计用 `designs=format_choice,quantity_code`。先完成 Wu 1 再运行 Wu 2。

```sh
set -e
designs=format_choice
cmd() { module=$1; shift; uv run --no-sync python -m "vlmbtom.commands.$module" "$@"; }
for task in aboody1 aboody2 baker1; do
  cmd read_scenes "$task"
  cmd run_task "$task" --designs "$designs" --send-baseline-requests
  cmd infer_mental_states "$task"
done
for task in wu1 wu2; do
  cmd run_task "$task" --designs "$designs" --send-baseline-requests
  cmd infer_mental_states "$task"
done
```

留出评分前，先完成匹配的开发集直接评分和推断。保留全部开发输出及含状态提案的 SQLite 缓存。留出集图片缓存为空时须允许直接评分发送新的基线请求。

在 `aboody1`、`aboody2`、`baker1` 上依次给 `read_scenes`、`run_task` 和 `infer_mental_states` 加 `--heldout`，仅运行留出试次。默认使用开发集。结果写入 `outputs/models/<model>/<task>/heldout/`。每次评分都向 `outputs/heldout_runs.jsonl` 追加记录。拟合格式取自同一模型和任务的开发结果，γ 按全部开发试次选择。缺少依据的行在摘要中注明；按价值选择仍逐试次进行。

| 顺序 | 留出命令（沿用开发阶段的 shell、模型与设计） |
| --- | --- |
| 1 | `for task in aboody1 aboody2 baker1; do cmd read_scenes "$task" --heldout; done` |
| 2 | `for task in aboody1 aboody2 baker1; do cmd run_task "$task" --heldout --designs "$designs" --send-baseline-requests; done` |
| 3 | `for task in aboody1 aboody2 baker1; do cmd infer_mental_states "$task" --heldout; done` |

## 已保存的运行文件



| 共享文件夹中的文件 | 本地仓库中的位置 |
| --- | --- |
| `README.md` | 共享文件夹说明 |
| `models/<model>/<task>/` | `outputs/models/<model>/<task>/` |
| `heldout_runs.jsonl` | `outputs/heldout_runs.jsonl` |
| `cache/vlm_replies.sqlite` | `.cache/vlm_replies.sqlite` |

放好回复缓存后，下节的命令可重放运行过程，无需发送请求。

## 仅缓存重放

准备匹配的任务数据、已保存的读图记录，以及含所选模型和选项所需全部回复的数据库。选择图片基线时须包含两种选项顺序。

```sh
uv run --no-sync python -m vlmbtom.commands.run_task aboody2 --scenes reader --designs format_choice --cache-only
uv run --no-sync python -m vlmbtom.commands.infer_mental_states aboody2 --cache-only
```

## 输出文件

转换的任务位于 `outputs/tasks/<task>/`。下表以读图运行目录 `outputs/models/<model>/<task>/` 为基准。真值运行使用 `truth_scenes/`。直接评分带 `--trials` 时将全部输出放入 `subsets/<所选试次的哈希值>/`；推断仍读取完整运行的输入，并在其输出目录下单独保存子集。

### Aboody 和 Baker 读图器

| 路径 | 内容 |
| --- | --- |
| `reading/<reader>/<id>.json` | 所选场景及依据。餐厅保存细化证据，省略初始候选。场景为空时，`failure` 保存原因。海盗记录还含网格。 |
| `reading/accuracy/<reader>.json` | 逐试次与参考场景或独立像素测量的比较。 |
| `reading/diagnostics.json` | 读图 token 总量、重试次数及缺失选项名。 |

### Wu 动画读图器

| 路径 | 内容 |
| --- | --- |
| `reading/episodes.json`, `reading/summary.json` | 记录所选几何、逐帧面板读数；通过 `failures` 和 `no_scene_reason` 查找淘汰原因。摘要统计试次与失败数。 |
| `reading/reading_log.jsonl` | 请求事件保存参数、回复、缓存命中与耗时。随后单独的选项评分事件记录 `option_mass`、`covered`。选择与失败事件记录决策和原因。 |

### Wu 像素核查

| 路径 | 内容 |
| --- | --- |
| `pixel_check.json`, `authored_pixel_check.json` | 各字段的像素一致数及差异记录，作者场景的比较仅适用于 `wu1`。 |

### 量函数比较

| 路径 | 内容 |
| --- | --- |
| `representation/quantity_code.json` | 提案集合及逐试次的 `id`、`scene`，并含各候选的 `text`、`data`、`entries`。 |

### 直接评分程序

| 路径 | 内容 |
| --- | --- |
| `texts.json` | 任务指令、问题、可选题组及 Wu 的屏幕措辞。 |
| `representation/format_choice.json` | 每种格式的读图次数、试次标识、通过的格式与提案尝试。 |
| `representation/format_choice/<form>.json`, `representation/format_choice_quality.json` | 按格式保存逐试次读法、错误、文本及评分，并汇总质量与覆盖率。 |
| `representation/choice.json` | 双设计及仅格式运行写入本文件，记录拟合胜者与逐试次选择；留出集重复开发胜者；格式选择还保存逐试次价值选择。单设计运行另写 `designs/<design>/choice.json`。 |
| `ratings.json`, `diagnostics.json`, `summary.md` | 试次标识与预测序列、失败及主客户端用量、比较摘要。单设计运行写在 `designs/<design>/` 下。通用 note 适用于标量评分，分布题的评分为概率。 |

### 心理状态推断

| 路径 | 内容 |
| --- | --- |
| `mental_states/{states,likelihoods,choices,sharpness}.json` | 状态提案与先验、读法似然与后验、所选格式及拟合锐度。 |
| `mental_states/{ratings,direct_thinking,coverage,diagnostics}.json` | 按试次排列的预测、单条思考回答或错误、缺失格式与失败细节。 |
| `mental_states/summary.md`, `mental_states/summary.json` | 点估计、开发集有限试次–问题对数或留出集总试次数、缺失预测及 Wu 结局分层。 |

### 两种评分流程共用的评估程序

| 路径 | 内容 |
| --- | --- |
| `references.json` | 与待评估评分同目录，含对齐的试次标识、问题标签、被试均值与常数及可用的 Wu 设计意图标签。 |
| `metrics.json` | 逐题、分组及合并的 Pearson r、MAE 和试次自助抽样区间，另含明确指定的配对差异。 |
| `split_half.json` | 被试分半一致性、区间、MAE 和校正信度。 |

读图裁图及标注位于 `reading/pictures/<id>/`。直接评分子集仍读取 Aboody/Baker 完整读图文件。单设计运行共用读法、文本及质量记录。每种启用的设计在 `representation/choices/<design>.json` 发布选择及对应评分路径。仅运行量函数时评分选择写入 `designs/quantity_code/`。有效性检查保存覆盖率、评分和中点计数，跳过参考值、指标和分半。量函数均值排除不可用预测。分布题预测为概率。推断即使选择子集或自定义输出也读取完整 reader 输入。留出评分覆盖选项排除图片时，直接摘要可能将首个剩余序列标为图片基线；应按 ratings.json 的键识别。直接思考混合评分键为 `format_choice/all_formats_mixed/direct_thinking`。

## 命令参数

命令前缀为 `uv run --no-sync python -m vlmbtom.commands.<command>`。所有命令支持 `-h/--help`，开关默认关闭，任务名为必填位置参数。

| 命令 | 选项和默认值 |
| --- | --- |
| `check_api` | 无需任务名，仅支持帮助选项。 |
| `build_aboody_tasks` | 默认转换两个实验；指定 `--check-pictures` 为 `dev` 或 `all` 时改为核查已转换的蛋场图片。 |
| `build_baker_tasks` | 构建两个任务。内部选项 `--read-mat` 在 data-build 依赖环境内执行转换。 |
| `read_scenes TASK` | 仅限 Aboody/Baker。`--cache-only` 仅读缓存回复；`--heldout` 指定留出集。 |
| `run_task TASK` | `--scenes` 默认 reader，可选 truth。`--designs format_choice,quantity_code` 默认两种，也可指定单种。`--cache-only` 仅用已有回复；非重放时 `--send-baseline-requests` 允许新图片基线请求。`--trials ID ...` 选取已知开发试次，默认完整划分。`--validity-only` 要求指定试次且仅用 format_choice。`--heldout` 拒绝上述两个子集选项。 |
| `run_task --tool-pairs` | 默认对 frames、scene_text 和候选文本进行 forced_choice。可用逗号分隔增减项，如 `--tool-pairs=-frames:forced_choice,+frames+quantity_code:forced_choice`。可指定 quantity_code/seed-0 至 seed-4 及获选设计别名。唯一图文组合是 frames+quantity_code。启用 format_choice 后始终读图并评分。 |
| `infer_mental_states TASK` | `--methods` 可传 poles、proposed 中一项或多项，默认两项。`--candidates` 可传 positions、grid、scene_graph、predicates、everything，默认全部。`--proposed-candidates` 仅覆盖 proposed 的格式列表。`--cache-only` 仅读缓存。`--trials ID ...` 限定已知开发试次。`--output-dir` 默认为 reader 输出下的 mental_states。`--ratings-file` 默认读取格式选择文件指定的图片评分。`--heldout` 与 trials、output-dir、ratings-file 均互斥。 |

留出模式仅支持 aboody1、aboody2、baker1。两个评分命令在开发集上均接受六个任务名。
