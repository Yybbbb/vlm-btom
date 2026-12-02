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
| 试次的 `queries`、`groups` | `baker1` 中按该试次学生措辞的问题。单独 VLM 基线使用这些问题；模型各部分使用任务级问题，措辞中的学生为 Harold。 |
| `instruction_images` | 指令中的图片，按顺序排列；`instructions` 用 `{{picture N}}` 标出每张图的位置。 |
| `instructions` | 餐厅引导试次可用试次指令记录餐车全部营业的条件。直接评分运行器使用任务级指令，推断在有试次级指令时使用试次级指令。 |

## 与被试材料的差异 {#differences-from-participant-materials}

- 指令材料遵循 CogGym 的规则，规则从其[提示构建程序](https://github.com/lance-ying/coggym/blob/c88401de8822bf27fbaff7246718b10ccfc702b7/evaluation/prompt_builder.py)（提交 c88401d）复制到 `vlmbtom.tasks.instruction_rule`。每个指令画面是一个模块。只发送 `instruction` 类型的模块，因此省去理解测验；ID 表明是教程、练习、演示、测验或测试试次的模块整体省去；讲述练习试次的模块保留文字、去掉图片；文字中有关教程和练习的句子删去；来自教程、练习或演示文件夹的图片省去。发送的每个模块先给文字，再给其图片。蛋场和海盗任务使用 CogGym 自带的模块（`instruction.jsonl`）；Wu 和餐车任务的画面按 CogGym 的做法赋予模块类型和 ID（见下文）。与 CogGym 有一处不同，适用于所有任务：与紧接其前发送的图片逐字节相同的图片只发送一次，随该副本的文字仍在原处发送。原因：模型刚收到同一张图片，只发一次可节省词元。此规则在蛋场和餐车任务中各省去一张图片（见下表）；中间隔有其他图片的副本照常发送。
- 凡携带指令的请求都包含这些材料。回答被试问题的请求（单独 VLM，以及评分一致性消融中对读法文字的强迫选择评分）还附上图片，每张标为 Instruction picture N，放在所属模块的文字之后；动图按全部帧发送。属于模型各部分的请求（格式设计、读图、状态与先验、关键步骤、似然）得到同样的指令文字，每张图片处写作“[picture not shown]”。

| 任务 | 发送：图片（图像数） | 省去：图片（图像数） |
| --- | --- | --- |
| `wu1` | 6（60） | 讲解示例试次的各页，从“Here is an example grid…”到“The red player succeeded this time!”（演示模块）：8（8）。示例题页及其回放 GIF：1（14）。理解测验题：1（1）。两个开始页（“Correct! You will now see 24 different scenarios…”、“Remember, …”）：无图片。 |
| `wu2` | 6（68） | 讲解示例试次的各页，从“Let's watch an example…”到“… succeeded!”（演示模块）：13（13）。示例题页及其回放 GIF：1（19）。理解测验题：1（1）。两个开始页：无图片。 |
| `aboody1` | 6（6） | 理解测验题（`comprehension_quiz_01`）：无图片。重复的图片（CogGym 发送 7（7））：随 `instruction_07` 的 `exp1-013.jpg`，即带箭头的田地图，与紧接其前随 `instruction_06`（其文字介绍了箭头）发送的 `exp1-007.jpg` 逐字节相同：1（1）。`instruction_07` 保留文字；原问卷只显示这张图一次。 |
| `aboody2` | 5（5） | 理解测验题（`comprehension_quiz_01`）：无图片。 |
| `baker1` | 14（14） | 演示画面 17 和 21（Harold 的行走和午餐，逐步点击的 GIF）：2（18）。画面 16 的图片：1（1）。画面 13 的重复图片，与紧接其前发送的画面 12 图片逐字节相同：1（1）；其文字“For instance, from his current location, Harold cannot see whether the Lebanese truck is there:”保留。画面 20（请求中的画面 19，“… as shown to the right.”）上的同一图片照常发送：中间隔有其他图片。画面 26“Press the "Next" button to begin.”及界面说明行（“Press "Next" to begin an animation of Harold's path.”、“For example, click "Next" to see Harold eating lunch one day.”、动画状态行）；图片中的点击标签。 |

- Wu：`instruction_pages` 的每一页和结束页各为一个模块。显示示例试次帧的页面（Wu 1 为 `trials/E`，Wu 2 为 `trials/0`）是讲解示例的演示，属演示模块。规则页及其演示 GIF、带标注的帮助与阻碍示例（Wu 2 为成功与失败）和结束页属指令模块。理解测验题、示例题页和开始页不读取。
- 餐车任务的指令来自 `expt_familiarization.m` 的 26 个熟悉阶段画面，按顺序排列；每个画面给出它在上一画面下方新增的文字，新的一页则给出全部文字，均不含界面说明行。每个画面是一个模块，分类见下表；发送的 23 个画面在请求中编号 1–23（“Screen N of 23”）。“Some videos will "pause" partway through the student's movement…”保留，因为它说明的是试次本身。MATLAB 运行时绘制的图片（画面 4–21）用校园绘图程序依据 `expt_familiarization_scenario.m` 和各画面的标注（“?”、“Aha!”、“Harold thinks...”、箭头以及车位和餐车标签）重绘，存于 `outputs/tasks/baker1/familiarization/`，不画点击标签（“Play: click to see next step”、“Pause”）；两段逐步点击的动画存为包含全部帧的 GIF；未作动画绘制的路径只取最终状态，与被试所见一致。18 张图片（34 幅图像）全部写出，发送其中 14 张（14 幅）。与 MATLAB 图形的差别：方形格子而非拉伸的坐标轴、标注文字以箭头尾端为中心、字体不同。试次各帧保留被试看到的地图下方一行（“Play: click to see next step”，最后一帧为“Pause”）。

| 画面 | 模块 | 理由 |
| --- | --- | --- |
| 1 | 指令 | 校园、餐车及其停车位；学生选择往哪里走。 |
| 2 | 指令 | 任务，以及示例会说明画面的各项内容。 |
| 3 | 指令 | 学生想要什么：尽快吃饭，只为更好吃的食物多走路。 |
| 4 | 指令 | 校园地图。 |
| 5 | 指令 | 小脸标出学生的位置。 |
| 6 | 指令 | 停车位为黄色；学生知道每个车位。 |
| 7 | 指令 | 餐车以首字母标注；每天来哪些餐车各不相同。 |
| 8 | 指令 | 只有一辆餐车、留有空位的一天。 |
| 9 | 指令 | 任何餐车都可停在任何车位。 |
| 10 | 指令 | 建筑为黑色；学生知道每座建筑。 |
| 11 | 指令 | 建筑遮挡视线；“?”标出学生看不到的车位。 |
| 12 | 指令 | 阴影标出学生看不到的区域。 |
| 13 | 指令 | 被遮挡的车位可能停着 Lebanese 餐车（图片与画面 12 相同，与原程序一致；只随画面 12 发送一次）。 |
| 14 | 指令 | ……或 Mexican 餐车。 |
| 15 | 指令 | ……或没有餐车。 |
| 16 | 文字为指令，图片为演示 | 文字说明学生可以走到能看见被遮挡车位的地方；图片是画面 17 中 Harold 行走的第一帧，餐车被红色“?”对观看者遮住。 |
| 17 | 演示 | Harold 走到看见 Lebanese 餐车为止：“Aha!”（6 帧）。 |
| 18 | 指令 | 学生可能知道或认为看不到的车位里有什么（“Harold thinks...”）。 |
| 19 | 指令 | ……或加以猜测（“Harold thinks...”）。 |
| 20 | 指令 | 吃饭前后的脸；图片如文字所说显示吃饭前的脸（与画面 12、13 图片相同，与原程序一致；中间隔有其他图片，照常发送）。 |
| 21 | 演示 | Harold 走去看见 Lebanese 餐车，再回到 Korean 餐车吃饭（12 帧）。 |
| 22 | 指令 | 试次中是其他学生。 |
| 23 | 指令 | 布局各不相同；学生知道建筑和车位；观看者看得到所有餐车，学生只看得到视野内的。 |
| 24 | 指令 | 任务：用偏好和信念解释每个学生的行为。 |
| 25 | 指令 | 部分视频在学生吃饭前暂停。 |
| 26 | 不发送 | 只剩界面说明行。 |

- Wu 2 的人名凡出现处都标明颜色，例如试次 1 画面上的问题“What was Alex (written in blue) intending to do?”，该试次的格式提案带有这一问题。
- 每个餐车试次的学生从 `names.m` 取得名字和代词，取法与 `run_experiment.m` 相同，即 `ind2sub([6 26], randperm(78))`：场景 i 取 1–78 的一个随机排列中的第 i 个数 d，名单为 `mod(d-1, 6)+1`，行为 `ceil(d/6)`，因此每一行依次轮遍六个名单，只用到第 1–13 行，任两个场景的名字都不同。排列使用种子 0（`STUDENT_NAME_SEED`）。单独 VLM 基线按每个试次的学生提问，例如“Select the responses that provide the best explanation for Arnold's behavior:”（名字以 s 结尾时如原程序写作“Hans' behavior”）。熟悉阶段保留已构建的 Harold（原程序在 Harold 和 Harriet 中随机取一），模型各部分亦然。
- 原分析排除了餐车场景 11、12、22、71、72（`analysis_excluded`）；读取函数在所有运行和评分中都排除这些场景，`baker1` 因此有 73 个试次。
- Wu 的两个选项是滑块两端的标签“definitely help the red player”和“definitely hinder the red player”；选择帮助的概率对应 100。
- Wu 直接强迫选择使用共用的 `wu1` 题干“What was the blue player intending to do?”，Wu 2 亦然，不含玩家名字；格式提案使用画面上的措辞。读取函数的参考场景依据作者网格以及从 PNG 解码的位置和面板文字。
- Wu 的回放动画（`full.gif`，与问题一同显示）不发送：其各帧与步骤帧重复，而步骤帧全部发送。
- `baker1` 将被试看到的随机化画面统一绘成一个标准版本，熟悉阶段亦然（Korean、Lebanese、Mexican 依此顺序；第 1 种脸）。
- `baker2` 数据标明图片按发表图重绘，问题和指令据论文重建，原始答题界面不可用。
- 单个问题的附图不随提示发送；选项文字指明配置。
- `baker2` 的指令引语为“A published paper describes what participants in a psychology experiment were told:”，题组问题为“Which configuration of the carts is the real one?”

其余任务使用“Participants in a psychology experiment read these instructions:”引出指令。

## `vlmbtom.tasks`

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `instruction_rule.py` | `sent_modules`, `marked_text`, `plain_text` | 从 CogGym 提示构建程序复制的指令规则：每个模块发送的文字和图片，以及把各模块图片标在其文字之后的指令文字，与紧接其前发送的图片逐字节相同的图片只发送一次。 |
| `wu.py` | `human`, `load`, `parse_grid`, `repo_dir`, `trials`, `truth` | 按试次将原始网格和动画帧与对应的被试回答配对。 |
| `aboody.py` | `align_egg_record`, `human`, `labels`, `load`, `pirate_picture` | 按图片左右对齐蛋场，将海盗路线转换为场景坐标。 |
| `wu_frames.py` | `pixels`, `with_paths` | 从像素解码 Wu 画面中两名玩家、目标和箱子所在的格子及面板文字；跨帧追踪箱子和玩家。供读取函数生成参考场景，固定 Wu 读图器也使用。 |
| `baker.py` | `human`, `load` | 校园任务的欲望评分共用题干，各自保留量表；信念与餐厅配置按概率分布处理。每个校园试次另得其自身问题的题组。 |
| `baker_pictures.py` | `truck_step`, `familiarization_picture`, `hall_still` | 转换数据、餐车熟悉阶段图片（不含点击标签）与重建读图结果共用绘图函数。 |

`vlmbtom.commands.build_aboody_tasks` 将被试评分与 OSF 场景对齐，并写出 CogGym 规则发送的指令材料。`vlmbtom.commands.build_baker_tasks` 重建校园动画、熟悉阶段画面（作为模块，`FAMILIARIZATION_DEMO_SCREENS`、`FAMILIARIZATION_DEMO_PICTURES`）和餐厅图片，并按每个校园试次的学生写出其问题。
