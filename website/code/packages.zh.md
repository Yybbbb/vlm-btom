# 各任务软件包

在 `vlmbtom.scene_reading` 下，Wu 的 `__init__.py` 仅包含包说明，其余各包的 `__init__.py` 导出[驱动接口](scene-reading.zh.md)。

## `wu`

Wu 共用采样设置，单独执行裁图、追踪、选择与记录。由 `read_scenes wu1` 或 `wu2` 运行，随后进行像素核验。

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `grid.py` | `edge_scores`, `lines_grid`, `patches`, `trimmed_lines` | 定位网格线，以便在连续各帧裁出相同格子。 |
| `panel.py` | `read_panel`、`rectangle`、`save_crop` | 整帧读取计时与结果。另用格子裁图核对颜色和持箱状态。 |
| `pointing.py` | `initial_scene`, `prompt`, `validate` | 先检查首帧坐标，再用这些坐标开始追踪。 |
| `tracking.py` | `track_objects` | 用首帧物体匹配后续画面中的格子，并衡量所得轨迹能否重现各帧。 |
| `scene.py` | `canonical`, `invalid_reason` | 在 `with_paths`（[任务](tasks.zh.md)）跨帧连接的轨迹上，检查记录的移动是否可行。 |
| `reader.py` | `read_trials` | 保存选定的场景序列及请求日志，便于按试次追查失败原因。 |
| `pixel_check.py` | `compare` | 以 `pixels`（[任务](tasks.zh.md)）直接从画面解码的颜色与符号，以及 `wu1` 的作者动作，独立核验读图结果。 |

## `aboody1`

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `experiment.py` | `context` | 以指令图中的箭头为模板，在重绘时标出所选蛋场。 |
| `grid.py` | `locate` | 定位网格交点，以便按行列报告蛋的位置。 |
| `render.py` | `Reconstruction`, `Reconstruction.error` | 按实测网格重绘候选蛋场，计算与原图的差异。 |
| `scene.py` | `compare`, `invalid` | 剔除不可能的蛋场布局，再将选定的蛋场与试次参考值比较。 |
| `crops.py` | `classify`, `refine`, `samples` | 按裁图分数采样物体标签，再用整图检验修改标签的效果。 |
| `objects.py` | `detect`、`assemble` | 定位可见物体，并用分类标签组装蛋场场景。 |

## `aboody2`

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `experiment.py` | `accuracy` | 用原图核验读数，同时保存作者给出的四个量以供对照。 |
| `grid.py` | `boundaries` | 定位海面网格边界，以便将读出的格号对应回原图。 |
| `numbered.py` | `assemble`, `display` | 给图像区域编号，让读图器无需估计坐标即可指认物体。 |
| `reader.py` | `select` | 根据重绘误差与多数意见，从编号区域的回复中选出有效场景。 |
| `render.py` | `Reconstruction`, `Reconstruction.error` | 在实测海面网格上绘出候选物体，与原图比较。 |
| `scene.py` | `invalid`, `neighbors`, `quantities` | 检查岛屿形状，并量出推断场景中的岛屿大小与路线距离。 |
| `pixel_check.py` | `measure` | 从像素直接测量岛屿与路线，作为独立核验基准。 |
| `evaluation.py` | `compare` | 逐项对照读数与像素测量结果，找出场景中读错的部分。 |

## `baker1`

| 模块 | 入口 | 用途 |
| --- | --- | --- |
| `experiment.py` | `read_trial` | 从首帧物体裁图出发，读取有序动画。 |
| `perception.py` | `geometry`, `track` | 用播放栏估计格距，再追踪首帧的人脸纹理，还原学生路线。 |
| `reader.py` | `read` | 合并相同的校园场景，将得到该场景的所有样本都计入支持数。 |
| `evaluation.py` | `assess` | 将所选场景的各字段与对应试次真值比较。 |

## `baker2`

| 模块 | 入口 | 用途 |
| --- | --- | --- |
| `experiment.py` | `context` | 按试次指令优先确定餐车开放条件。 |
| `grid.py` | `locate` | 定位可通行格和车位，确定所报路线能经过哪些位置。 |
| `reader.py` | `read` | 比较有效路线的重绘图，识别最贴近餐厅原图的路线。 |
| `refinement.py` | `refine` | 增删绕行段或更改最后一步，检验路线是否更符合原图。 |

## 运行命令

| 模块 | 用途 |
| --- | --- |
| `python -m vlmbtom.commands.run_task <task>` | 直接对试次图片评分（仅 VLM），并按提出的各格式读图 |
| `python -m vlmbtom.commands.infer_mental_states <task>` | 依据这些读法推断心理状态（组件 4–8） |
| `python -m vlmbtom.commands.read_scenes <task>` | 运行固定读图器，并按任务规则检查读图结果；与模型无关 |
| `python -m vlmbtom.commands.build_aboody_tasks` | 转换 Aboody 数据 |
| `python -m vlmbtom.commands.build_baker_tasks` | 重建 Baker 任务与图片 |
| `python -m vlmbtom.commands.check_api` | 检查 API 连接 |
