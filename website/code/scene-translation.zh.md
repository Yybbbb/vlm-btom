# 场景翻译（组件 3）

渲染比对需要把每份读法变成其任务的场景。场景翻译用一个只含文字的 VLM 请求把一份读法变成该场景，请求看不到任何图片，也看不到真值。翻译者写出该任务的布局（[布局](#layouts)）；Wu 中可由各帧推出的字段由代码补上，因此每个保存的场景都采用 `drawing.true_scene` 返回的布局，`drawing.draw` 能据此重画每一张图。内置评分器把翻译者写出的内容与该试次真实场景的相同部分比较。代码在 `src/vlmbtom/ablations_0_3/scene_translation.py`（布局、请求、结构检查、模式、记录）和 `translation_grader.py`（评分器）中；命令是 `run_scene_translation`。

## 请求 {#request}

| 部分（按顺序） | 内容 |
| --- | --- |
| 指导语 | 该试次的指导语文字（不含图片），与各检查收到的相同。 |
| 图片 | “The trial has N pictures (Frame 0 to Frame N − 1, in the order shown). You do not see them.”，后接从图片文件读出的像素尺寸，即组件 0 的提议所给的那句话（`proposer.picture_size`，例如“The frames are 647 × 407 pixels.”）。 |
| 读法 | 读法文本，与组件 4–8 收到的完全相同。 |
| 格式定义 | 格式的对象、坐标系和条目定义，仅当文本中尚未包含坐标系和每条定义时才加入。`run_task` 写出的读法总是包含它们。 |
| 场景布局 | 该任务固定的描述：各字段及其含义、格子坐标约定以及格子在图中的位置（[布局](#layouts)），然后是场景的 JSON 形式及每个取值的类型。 |
| 本试次图片中测得的网格 | 仅 `aboody1` 和 `aboody2`（[网格几何](#grid-geometry)）。 |
| 所问部分（分组模式） | 各部分的顺序、本次所问部分及其 JSON 形式；从第二部分起，还有之前已翻译的部分，以 JSON 给出。 |
| 任务 | 填入读法陈述或蕴含的每个取值，用给出的几何信息把其他单位、坐标系或名称换算成布局的。覆盖整张图的坐标系跨越图片的实际尺寸，因此其位置按图片尺寸与坐标系范围之比缩放；读法的格子网格与给出的网格几何不一致时，以给出的几何为准。只有无法得知的取值才写 null；为每个取值加标签（[回复](#reply)）。整个场景的请求以“Translate the reading into one scene of this layout”开头；某一部分的请求以“Translate this part of the scene from the reading”开头，其示例标签路径都是该部分的路径。 |

思考遵循 `VLM_THINKING`：请求不设置 `enable_thinking`，开关开启时客户端发送其默认预算 16,000（`DEFAULT_THINKING_BUDGET`）。回复为 JSON，`max_tokens` 为 131,072（`SCENE_TRANSLATION_TOKENS`，即服务的上限 `MAX_OUTPUT_TOKENS`），即思考之后的回复空间。被服务截断的回复（finish reason 为 `length`）属于结构错误，获得那一次纠正。

## 布局 {#layouts}

| 任务 | 翻译者写出的字段 | 格子在图中的位置 |
| --- | --- | --- |
| `wu1`、`wu2` | `grid`（宽、高）、`walls`（每面墙写成它隔开的两个相邻格子）、`goal`、`frames`（逐图：`red`、`blue`、`boxes`）、`display`（逐图：`time_left`、`result`、`held`） | 格子 [x, y]：x 为列，左起为 0；y 为行，上起为 0；格子 80 像素，格子 [x, y] 横向覆盖像素 80x + 3 到 80x + 82，纵向覆盖 80y + 3 到 80y + 82；一张图为 80 · width + 7 + 160 乘 80 · height + 7 像素（网格、7 像素的墙、160 像素的侧栏）。来自 `scene_reading/wu/render.py`。 |
| `baker1` | `size`、`buildings`（`origin` 左下格、`size`）、`parking_spots`（两个）、`trucks`（每种菜系一个：`cuisine`、`cell`）、`path`（每图一个格子）、`eating`（最后一张图中） | 格子 [x, y]：x 为列，左起为 1；y 为行，下起为 1；格子 48 像素，格子 [x, y] 的中心在像素 (48x, 48(height + 1 − y))；一张图为 48(width + 1) 乘 48(height + 1) + 48 像素（地图，然后是播放提示条）。来自 `tasks/baker_pictures.py`。 |
| `aboody1` | `choice`、`left` 和 `right`（各含 `entrance` [1, 0, 0]、写成 [node, x, y] 的 `eggs`、`prize_node`） | 彩蛋位于网格线交点上：x = 0–24，从田地内侧边缘向外；y = 0–18，从下往上；网格线间距约 11.2 像素，内侧边缘约在像素列 303 和 448，底线约在像素行 238。来自 `tasks/aboody.py` 和 `scene_reading/aboody1/grid.py`。 |
| `aboody2` | `width`、`height`、`land`（除沙滩外的岛屿格子）、`beach`、`ship`、`map`、`fetched_map` | 格子 [x, y]：x 为列，左起为 0；y 为行，上起为 0；位于列线 x 与 x + 1、行线 y 与 y + 1 之间。 |

null 处处表示空白，只有布局赋予它含义的地方除外：Wu 侧栏的 `result`（未显示结果）和 `baker1` 餐车的 `cell`（该餐车不在校园里）。

`baker1`、`aboody1` 和 `aboody2` 的翻译者写出 `drawing.true_scene` 的完整布局。`wu1` 和 `wu2` 的其余字段由 `derived` 从各帧推出：`boxes`（每个箱子的起点和终点）、`box_tracks` 以及 `red_path`、`blue_path` 由 `tasks/wu_frames.with_paths` 推出，真实场景的这些字段也由该函数构建；每个侧栏项的 `boxes` 从对应的帧复制。所需的任一帧内格子（玩家或箱子）为空白时，`boxes`、`box_tracks` 和两条路径都为 null；空白的帧使对应侧栏项的 `boxes` 为 null。推出的字段没有标签，也不评分。

### 逐图测得的网格几何 {#grid-geometry}

在 `aboody1` 和 `aboody2` 中，网格在图中的位置在试次之间会移动约一个像素（`aboody1` 的 19 个试次有 6 种不同网格，`aboody2` 的 18 个试次有 8 种）。因此它们的请求带有场景读取器自身代码在该试次图片中测得的网格，只依据网格线，从不依据物体：每条网格线的像素位置和平均间距。`aboody1`：`scene_reading/aboody1/grid.locate`，每块田地的竖线和横线。`aboody2`：`scene_reading/aboody2/grid.boundaries`，列线和行线，同时也给出了网格的列数和行数。在 `wu1`、`wu2` 和 `baker1` 中，网格的位置由网格尺寸决定，布局描述中的公式即已足够；结合图片尺寸，这些公式也给出网格尺寸。

## 回复及其标签 {#reply}

`{"scene": <场景>, "tags": {<路径>: "stated" | "filled_in" | "blank"}}`。路径是从场景顶层起的键和列表下标，用 `/` 连接。一条路径的标签覆盖其下的每个取值，较长的路径覆盖较短的路径，因此 `{"frames": "stated", "frames/5/red": "filled_in"}` 把 `frames` 中除 `frames/5/red` 外的每个取值标为 stated。`stated`：读法给出了该取值（任何单位、坐标系或措辞）；`filled_in`：由读法给出的内容推出；`blank`：因无法得知而为 null。每个请求中的示例路径（`PATH_EXAMPLES`）都位于该请求所问的内容中，并在每个试次的场景中存在。

## 结构检查 {#structure-check}

| 规则 | 错误示例 |
| --- | --- |
| 回复未在 `max_tokens` 处被截断（finish reason 为 `length`） | `the reply was cut off at the limit of 131072 tokens` |
| 回复是一个恰好含 `scene` 和 `tags` 的 JSON 对象；重复的键被拒绝 | `the reply is not one valid JSON object: duplicate JSON key: tags` |
| 场景及其中每个对象恰好含布局的键 | `the scene: missing keys beach` |
| 每个取值是其字段的类型或 null：一对是两个整数；整数、布尔值、枚举字符串；列表或对象 | `ship: expected [x, y], two integers, or null` |
| 布局固定的长度：每图一项（`frames`、`display`、`path`），每面墙两个格子，两个停车位，三辆餐车，每个彩蛋和入口三个数 | `frames: has 2 entries; the layout has one per picture (12)` |
| 每个标签键都指向场景的一部分，每个取值都有标签 | `ship has no tag` |
| 标为 `blank` 的取值是 null；null 必须是 `blank`，除非布局赋予 null 含义 | `ship is null, which here means blank, but is tagged stated` |
| Wu：格子全部给出的各帧须能让 `with_paths` 追踪箱子 | `frames: the number of boxes changes between frames` |

即使形状有误也检查标签，使所有错误都进入那一次纠正；只有在类型出错的取值或布局中没有的键之下，才跳过 null 的规则。有错误的回复会被退回一次：同一请求后附上错误（最多显示 20 条）和“Return the complete JSON object.”。传输失败不纠正。不检查任务规则（`scene_reading/rules.py`）：翻译出的场景可以违反规则，渲染比对会在 `draw` 抛出异常时看到这一点。

## 模式 {#modes}

| 模式 | 每份读法的请求 |
| --- | --- |
| `one_request` | 一个，针对整个场景。 |
| `grouped` | 每部分一个，按下表顺序；每部分的请求展示之前已翻译的部分；各部分按布局顺序合并为一个场景。翻译在第一个纠正后仍无效的部分处停止。 |

| 任务 | 各部分（按顺序）及其所含字段（`GROUPS`） |
| --- | --- |
| `wu1`、`wu2` | `layout`：`grid`、`walls`、`goal`；`agents_and_boxes`：`frames` 以及每个 `display` 项的 `held`；`panel`：每个 `display` 项的 `time_left` 和 `result` |
| `baker1` | `layout`：`size`、`buildings`、`parking_spots`、`trucks`；`path_and_eating`：`path`、`eating` |
| `aboody1` | `layout`：`left`、`right`；`choice_and_route`：`choice` |
| `aboody2` | `layout`：`width`、`height`、`land`、`beach`、`ship`、`map`；`choice_and_route`：`fetched_map` |

每个请求在位置 `stage="scene_translation"` 上提出，附任务、试次、格式、该读法在 `run_task` 中的序号、部分（`group`，仅分组模式）和尝试次数（1，纠正时为 2）。

## 记录与叶子 {#records}

每份读法一条记录：`scene`（`drawing.true_scene` 的布局，包括推出的 Wu 字段；空白取值为 null）、`tags`（翻译者写出的每个叶子的 `{叶子路径: 标签}`）、`faults`（纠正后仍存在的结构错误）、`mode` 和 `text_sha256`（该读法文本的 SHA-256，`text_hash`，使渲染比对能拒绝其他文本的翻译）。纠正后仍无效或传输失败的回复给出 `scene` 为 null、`tags` 为 `{}` 并附其错误；它从不被默认值替代。中途停止的分组翻译还保留 `parts`，即失败部分之前已翻译的有效部分（`{部分: {"scene", "tags"}}`），仅供诊断。

`leaves(scene)` 给出每个叶子及其路径。叶子是 null、布尔值、数、字符串，或恰好含两个数的列表（格子或点）；对象和其他列表会递归展开。路径用 `/` 连接键和列表下标：`frames/3/red`、`display/2/time_left`、`trucks/1/cell`、`path/4`、`eating`。布局中本应是列表或对象的地方若为 null，就是该路径上的一个空白叶子；空列表没有叶子。

## 内置评分器 {#grader}

`grade(task, trial, record)` 把记录中翻译者写出的内容（`written(task, scene)`）逐个叶子与 `drawing.true_scene(task, trial)` 的相同部分比较。

| 步骤 | 规则 |
| --- | --- |
| `aboody1` 的彩蛋 | 按位置评分：每个彩蛋 [node, x, y] 变为格子 [x, y]（一个叶子，另给曼哈顿距离；x 或 y 标为 blank 时标为 blank，否则其一为 filled_in 时标为 filled_in）及其节点；`prize_node` 变为它所指彩蛋的格子，不指向唯一彩蛋的 `prize_node` 除非标为 blank，否则评为错误。 |
| 顺序 | 每个顺序无意义的列表都在真实项与翻译项之间用最小代价指派（匈牙利算法）配对：一对项的代价先是其中评分叶子不正确的个数，再是曼哈顿距离之和，项内的列表也同样配对。距离的权重使整个指派的距离之和低于一个错误叶子，因此错误叶子最少的指派总是胜出，距离只用于打破平局；较长列表剩下的项排在最后。这些列表：Wu 的 `walls` 及每面墙的两个格子、每张图中的 `boxes` 和被拿的箱子 `held`；`baker1` 的 `buildings`、`parking_spots`、`trucks`；`aboody1` 的 `eggs`；`aboody2` 的 `land`。 |
| 给定的叶子 | 请求已经给出的叶子记为 `given`，除 `given` 外不计入任何计数：可由图片尺寸（Wu 的 `grid`、`baker1` 的 `size`）或测得的网格线（`aboody2` 的 `width`、`height`）得出的网格尺寸，`aboody1` 恒定的 `entrance`，以及 `aboody1` 彩蛋的节点（读法无法给出的标签）。 |
| 每个真实叶子的结果 | `correct` 或 `wrong`；翻译叶子标为 blank 或位于空白列表或对象之下时为 `blank`；翻译的列表更短时为 `missing`。两个叶子都是一对时，另给曼哈顿距离。 |
| 多余 | 翻译的列表比真值的长时，多出的叶子为 `extra`。 |
| 计数 | 总计（含 `given`）；按标签，给出该标签可能有的结果（`stated` 和 `filled_in`：correct、wrong、extra 及 `correct_share` = correct / (correct + wrong + extra)；`blank`：blank、extra；缺失的叶子没有翻译叶子，因而没有标签）；按 `GROUPS` 的部分，给出各结果的计数和 `correct_of_all` = correct 除以该部分的全部评分叶子。 |
| 行动路径误差 | 在行动路径的叶子上：各结果的计数、真实叶子数、其中成对叶子的距离之和，以及 error = 1 − correct / (真实叶子数 + extra)。 |

| 任务 | 行动路径 |
| --- | --- |
| `wu1`、`wu2` | 蓝方玩家的格子、各箱子和被拿的箱子在每张图中的位置（`frames/*/blue`、`frames/*/boxes`、`display/*/held`）：蓝方通过移动箱子来帮助或阻碍 |
| `baker1` | 学生在每张图中的格子（`path`） |
| `aboody1` | 所选的田地（`choice`）；布局中没有路线 |
| `aboody2` | 路线是否经过地图（`fetched_map`）；路线的曲线不在布局中，其停靠点（船、地图、沙滩）是布局字段 |

没有场景的记录不评分：每项结果为 null，`error` 给出其错误。评分中的路径是配对后场景的路径。

评分器的形式与比较对[渲染比对](render-and-compare.zh.md)公开，后者把翻译与其他参照场景比较：`graded_form` 把一个场景（连同记录的标签）转为评分器的形式（`aboody1` 的彩蛋与无序列表如上），`compare` 给出它与该形式下任一参照场景比较时每个叶子的结果；`grade` 两者都用。

## 运行 {#running}

```sh
uv run --no-sync python -m vlmbtom.commands.run_scene_translation [<task> ...] [--modes one_request grouped] [--pilot N] [--run NAME]
```

任务默认为有绘制器的五个（`wu1`、`wu2`、`baker1`、`aboody1`、`aboody2`），`--modes` 默认两种都运行。它只读取 `run_task` 保存的读法（`outputs/models/<model>[-thinking]/<task>/representation/`，文件夹由 `VLM_THINKING` 选择），不读取 `run_ablations_0_3` 首先加载的主模型推断结果，因此 `run_task` 一完成即可运行。翻译每个试次的每份有效读法，用 `--pilot N` 时只翻译前 N 个试次的。`--run NAME` 为运行命名（[续跑](../experiments.zh.md#resume-a-crashed-run)）。

| 文件（`<task>/ablations_0_3/scene_translation/`） | 内容 |
| --- | --- |
| `translations.json` | 试次 ID、`pilot`（N 或 null），以及按模式、逐试次、按格式：每份读法在 `run_task` 中的序号及其记录。 |
| `grades.json` | 试次 ID、`pilot`，以及按模式、逐试次、按格式：每条记录的评分。 |
| `diagnostics.json` | `corrected_scene_translation`（纠正后有效的回复在第一次尝试时的错误）和 `invalid_scene_translation`（仍无效或传输失败的回复），附试次、格式、读法序号、部分和模式。 |
| `run.json` | 运行名称。 |

试运行把同样的文件写到 `<task>/ablations_0_3/scene_translation/pilot/`，因此从不替换完整运行的文件；完整运行若使用试运行的 `--run`，会复用其已存的回复。

全部试次的请求数，不含纠正，最多（每试次 15 份读法）：

| 任务 | 试次 | `one_request` | `grouped` |
| --- | --- | --- | --- |
| `wu1` | 24 | 360 | 1,080 |
| `wu2` | 24 | 360 | 1,080 |
| `baker1` | 73 | 1,095 | 2,190 |
| `aboody1` | 19 | 285 | 570 |
| `aboody2` | 18 | 270 | 540 |
