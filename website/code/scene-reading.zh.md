# 场景读取

## 共用读图步骤

| 步骤 | 模块 | 入口 |
| --- | --- | --- |
| 在物体旁编号，或裁出物体及其周边，方便 VLM 辨认。 | `pictures.py` | `components`, `crop_context` |
| 取一次最可能的回复，再用五个种子采样，得到可供比较的场景描述。 | `sampling.py` | `proposals`, `parse_reply` |
| 用两种顺序给标签评分以减小顺序偏差。为每个物体选一个标签，组合成候选场景。 | `sampling.py` | `score_options`, `draws` |
| 用墨迹不符的比例或颜色差的平方衡量重绘图与原图有多接近。 | `comparison.py` | `class_error`, `rgb_error` |
| 每种有效场景只比一次。优先选最接近原图的重绘，相同时选支持数最多者，再相同则选最早的回复。 | `selection.py` | `groups`, `merge`, `score`, `select` |
| 逐试次保存读数以供复用，核验记录写入 `reading/accuracy/<reader>.json`。 | `records.py` | `collect` |

## 任务包接口

`vlmbtom.commands.read_scenes` 加载的四个包均提供以下接口。

| 名称 | 约定 |
| --- | --- |
| `ARM` | 标识任务使用的读图方法及其输出子目录。 |
| `load` | 读取所选数据集的试次。 |
| `context` | 从指令及试次信息补充画面可能缺少的条件，如哪些餐车营业。 |
| `read_trial` | 按顺序读图，返回所选场景及其依据。 |
| `accuracy` | 读图完成后才对照参考答案，避免答案影响场景选择。 |

## 各任务读图器

| 任务 | 读图器 | VLM 输入 | 选择或细化 |
| --- | --- | --- | --- |
| `wu1`, `wu2` | 动画跟踪 | 用首帧定位，整帧读取计时与结果，格子裁图核对颜色和持箱状态 | 选择重绘误差最小的首个轨迹，另记录颜色核查。 |
| `aboody1` | `candidate_crops` | 物体裁图；用原图判断所选蛋场 | 从最接近原图的重绘开始，逐个改标签，直到无法进一步接近原图。 |
| `aboody2` | `numbered_candidates` | 标号的前景物体 | 在最小误差回复中，每个区域标签及是否绕行取图均须过半，再验证组合场景。 |
| `baker1` | `candidate_crops` | 首帧物体裁图与首末帧人脸对照 | 按裁图分数采样物体标签，追踪有歧义时舍弃全部候选。两种进食状态均参与重绘比较，人脸分数仅作诊断。 |
| `baker2` | `cell_labels_path_refinement` | 编号格子 | 修改读出的格号序列，寻找更贴近图中路径的路线。 |


餐厅路径细化依次按重绘误差、路径长度及格子序列比较。

[各任务软件包](packages.zh.md)
