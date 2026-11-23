# 任务与数据

## 问题与开发试次

位置从 1 起算。Aboody 和 Baker 从第一个试次开始，每隔四个位置取一个作为开发试次，其余留出。

| 任务 | 判断 | 开发位置 |
| --- | --- | --- |
| `wu1` | 帮助或阻碍（0–100） | 全部 |
| `wu2` | 帮助或阻碍（0–100） | 全部 |
| `aboody1` | 对两侧奖品蛋的知情程度（0–100） | 1, 5, 9, … |
| `aboody2` | 海盗与地图的知情程度（0–100） | 1, 5, 9, … |
| `baker1` | 三项欲望评分及三种信念的概率分布（1–7） | 1, 5, …, 77 |
| `baker2` | 六种餐车配置中哪种是真实的（各 0–10） | 1, 5, 9, 13, 17 |

!!! warning "留出试次"
    `outputs/tasks/<task>/data.json` 和图片目录包含全部试次，直接访问没有保护。蛋场核查参数 `--check-pictures` 可取 `dev` 或 `all`，其中 `all` 会读取留出图片。任务读取函数访问开发集以外的数据须指定 `allow_heldout=True`。

在 `aboody1`、`aboody2`、`baker1` 上依次给 `read_scenes`、`run_task` 和 `infer_mental_states` 加 `--heldout`，仅运行留出试次。默认使用开发集。结果写入 `outputs/models/<model>/<task>/heldout/`。每次评分都向 `outputs/heldout_runs.jsonl` 追加记录。拟合格式取自同一模型和任务的开发结果，γ 按全部开发试次选择。缺少依据的行在摘要中注明；按价值选择仍逐试次进行。

## 任务格式

| 函数或字段 | 结构与用途 |
| --- | --- |
| `load` | 任务指令、带标签、上下限和端点文字的问题，以及按顺序排列且含标识、图片和真值的试次。 |
| `human` | 每个试次、每道题的评分按被试标识排列，空值表示缺答。 |
| `groups` | 可选题组含共同题干、有序标签及选项文本，可表示一个概率分布或多项独立评分。 |
| `mid_label` | 可选的问题字段，记录量表中点文字。 |
| `question_images` | `baker1` 的试次级答题图随图片和场景文本两种对照输入发送。 |
| `instructions` | 餐厅引导试次可用试次指令记录餐车全部营业的条件。直接评分运行器使用任务级指令，联合似然及直接思考评分在有试次级指令时使用试次级指令。 |

## 与被试材料的差异 {#differences-from-participant-materials}

- Wu 的两个选项由人工措辞，分别为“To help the red player”和“To hinder the red player”。
- Wu 直接强迫选择使用共用的 `wu1` 题干；格式提案及直接思考使用画面上的措辞。两种场景来源都需要作者网格以及从 PNG 解码的位置和面板文字。
- 校园任务保留熟悉阶段各段指令最完整的文字，并移除动画状态行。
- `baker1` 将被试看到的随机化画面统一绘成一个标准版本。
- `baker2` 数据标明图片按发表图重绘，问题和指令据论文重建，原始答题界面不可用。
- 单个问题的附图不随提示发送；选项文字指明配置。
- `baker2` 的指令引语为“A published paper describes what participants in a psychology experiment were told:”，题组问题为“Which configuration of the carts is the real one?”

其余任务使用“Participants in a psychology experiment read these instructions:”引出指令。

## `vlmbtom.tasks`

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `wu.py` | `human`, `load`, `parse_grid`, `repo_dir`, `trials`, `truth` | 按试次将原始网格和动画帧与对应的被试回答配对。 |
| `aboody.py` | `align_egg_record`, `human`, `labels`, `load`, `pirate_picture`, `split_at` | 按图片左右对齐蛋场，将海盗路线转换为场景坐标。 |
| `baker.py` | `human`, `load` | 校园任务的欲望评分共用题干，各自保留量表；信念与餐厅配置按概率分布处理。 |
| `baker_pictures.py` | `truck_step`, `hall_still` | 转换数据与重建读图结果共用绘图函数。 |

`vlmbtom.commands.build_aboody_tasks` 将被试评分与 OSF 场景对齐。`vlmbtom.commands.build_baker_tasks` 重建校园动画和餐厅图片。
