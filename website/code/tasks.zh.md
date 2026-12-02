# 任务与数据

## 问题与试次

每个命令都使用各任务的全部试次。

| 任务 | 判断 | 试次数 |
| --- | --- | --- |
| `wu1` | 帮助或阻碍（0–100） | 24 |
| `wu2` | 帮助或阻碍（0–100） | 24 |
| `aboody1` | 对两侧奖品蛋的知情程度（0–100） | 19 |
| `aboody2` | 海盗与地图的知情程度（0–100） | 18 |
| `baker1` | 三项欲望评分及三种信念的概率分布（1–7） | 73（不含场景 11、12、22、71、72） |
| `baker2` | 六种餐车配置中哪种是真实的（各 0–10） | 19 |

## 任务格式

| 函数或字段 | 结构与用途 |
| --- | --- |
| `load` | 任务指令、带标签、上下限和端点文字的问题，以及按顺序排列且含标识、图片和真值的试次。 |
| `human` | 每个试次、每道题的评分按被试标识排列，空值表示缺答。 |
| `groups` | 可选题组含共同题干、有序标签及选项文本，可表示一个概率分布或多项独立评分。 |
| `mid_label` | 可选的问题字段，记录量表中点文字。 |
| `question_images` | `baker1` 的试次级答题图标为 Question picture，随所有显示该试次或使用其问题的请求发送（关键步骤的选项问题除外）。 |
| `instruction_images` | 指令中的图片，按顺序排列；`instructions` 用 `{{picture N}}` 标出每张图的位置。 |
| `instructions` | 餐厅引导试次可用试次指令记录餐车全部营业的条件。直接评分运行器使用任务级指令，推断在有试次级指令时使用试次级指令。 |

## 与被试材料的差异 {#differences-from-participant-materials}

- 凡携带指令的请求都包含被试在试次前看到的全部画面，按顺序、不删节：指令页与示例页、示例题、理解测验题及其选项和正确答案、开始页。回答被试问题的请求（单独 VLM，以及评分一致性消融中对读法文字的强迫选择评分）还在原位附上其中的图片，标为 Instruction picture N；动图按全部帧发送（Wu 1 共 83 张，Wu 2 共 101 张，蛋场 7 张，海盗 5 张，餐车 34 张）。属于模型各部分的请求（格式设计、读图、状态与先验、关键步骤、似然）只得到指令文字，每张图片处写作“[picture not shown]”。
- 餐车任务的指令是 `expt_familiarization.m` 的 26 个熟悉阶段画面，按顺序排列；每个画面给出它在上一画面下方新增的文字，新的一页则给出全部文字，包括动画状态行。MATLAB 运行时绘制的图片（画面 4–21）用校园绘图程序依据 `expt_familiarization_scenario.m` 和各画面的标注重绘，存于 `outputs/tasks/baker1/familiarization/`；两段逐步点击的动画存为包含全部帧的 GIF；未作动画绘制的路径只取最终状态，与被试所见一致（18 张图片，34 幅图像）。与 MATLAB 图形的差别：方形格子而非拉伸的坐标轴、标注文字以箭头尾端为中心、字体不同。
- Wu 2 的人名凡出现处都标明颜色，例如“Alex (written in blue)”。
- 餐车信念题保留标题行“Select the responses that provide the best explanation for Harold's behavior:”。
- 原分析排除了餐车场景 11、12、22、71、72（`analysis_excluded`）；读取函数在所有运行和评分中都排除这些场景，`baker1` 因此有 73 个试次。
- Wu 的两个选项由人工措辞，分别为“To help the red player”和“To hinder the red player”。
- Wu 直接强迫选择使用共用的 `wu1` 题干；格式提案使用画面上的措辞。读取函数的参考场景依据作者网格以及从 PNG 解码的位置和面板文字。
- `baker1` 将被试看到的随机化画面统一绘成一个标准版本，熟悉阶段亦然（Harold；Korean、Lebanese、Mexican 依此顺序；第 1 种脸）。
- `baker2` 数据标明图片按发表图重绘，问题和指令据论文重建，原始答题界面不可用。
- 单个问题的附图不随提示发送；选项文字指明配置。
- `baker2` 的指令引语为“A published paper describes what participants in a psychology experiment were told:”，题组问题为“Which configuration of the carts is the real one?”

其余任务使用“Participants in a psychology experiment read these instructions:”引出指令。

## `vlmbtom.tasks`

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `wu.py` | `human`, `load`, `parse_grid`, `repo_dir`, `trials`, `truth` | 按试次将原始网格和动画帧与对应的被试回答配对。 |
| `aboody.py` | `align_egg_record`, `human`, `labels`, `load`, `pirate_picture` | 按图片左右对齐蛋场，将海盗路线转换为场景坐标。 |
| `wu_frames.py` | `pixels`, `with_paths` | 从像素解码 Wu 画面中两名玩家、目标和箱子所在的格子及面板文字；跨帧追踪箱子和玩家。供读取函数生成参考场景，固定 Wu 读图器也使用。 |
| `baker.py` | `human`, `load` | 校园任务的欲望评分共用题干，各自保留量表；信念与餐厅配置按概率分布处理。 |
| `baker_pictures.py` | `truck_step`, `familiarization_picture`, `hall_still` | 转换数据、餐车熟悉阶段图片与重建读图结果共用绘图函数。 |

`vlmbtom.commands.build_aboody_tasks` 将被试评分与 OSF 场景对齐。`vlmbtom.commands.build_baker_tasks` 重建校园动画、熟悉阶段画面和餐厅图片。
