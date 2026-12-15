# VLM-BToM · 六项实验的 VLM 基线结果

本目录包含 `qwen3.8-flash` 在六项社会推理实验中的 **11 个逐次评分 CSV**，供队友与人类评分、VLM-BToM 主模型预测逐题比较。每行对应一个场景、一个评分目标、一种基线的一次采样。分析直接读取 CSV；[python/](python/) 保存生成和复核分数的脚本。

## 选哪个文件

“重复”指每个场景内，每个目标在每种基线下的采样次数。文件链接后的数字为评分行数。

| 实验 | 场景 | 每场景评分目标 | 量表 | 重复 | medium | low |
|---|---:|---|---|---:|---|---|
| Wu1 | 24 | 蓝方意图帮助还是阻碍红方到达目标 | 0–100，高分表示帮助 | 20 | [wu1_medium.csv](wu1_medium.csv) · 1920 | [wu1_low.csv](wu1_low.csv) · 1920 |
| Wu2 | 24 | 在需要递归推理的互动中，判断蓝方的帮害意图 | 0–100，高分表示帮助 | 20 | [wu2_medium.csv](wu2_medium.csv) · 1920 | [wu2_low.csv](wu2_low.csv) · 1920 |
| Aboody1 | 19 | Sarah 选择前对左、右场地奖品位置各知道多少：`left_knowledge`、`right_knowledge` | 0–100，高分表示更清楚 | 20 | [aboody1_medium.csv](aboody1_medium.csv) · 3040 | [aboody1_low.csv](aboody1_low.csv) · 3040 |
| Aboody2 | 18 | 海盗原先对宝藏位置知道多少（`pirate_knowledge`）；他们认为地图提供多少位置信息（`map_knowledge`） | 0–100，高分表示知道更多或认为地图更有信息 | 20 | [aboody2_medium.csv](aboody2_medium.csv) · 2880 | [aboody2_low.csv](aboody2_low.csv) · 2880 |
| Baker1 | 73 | 三项喜好 `desire_korean/lebanese/mexican`；三项初始信念 `belief_lebanese/mexican/none`，即认为问号处是哪辆餐车或没有餐车 | 1–7，高分表示更喜欢或认为更可能 | 3 | [baker1_medium.csv](baker1_medium.csv) · 5256 | [baker1_low.csv](baker1_low.csv) · 2628 |
| Baker2 | 19 | 对北、西、东三个位置的六种餐车排列逐一评分。标签如 `north_C_west_B_east_A` | 0–10，高分表示该布局更可能 | 3 | [baker2_medium.csv](baker2_medium.csv) · 1368 | — |

## 怎样读分数

| 作答方式 | 关闭 thinking | 开启 thinking（low 或 medium） |
|---|---|---|
| 直接输出原量表数值 | B1 | B4 |
| 根据最终答案位置的 A/B token 概率，换算为原量表分数 | B2 | B3 |

`score` 已统一到表中的量表方向。B2/B3 会交换高低端点的 A/B 标签，读取 `score` 时无需再翻转。保留 `status`：`direct` 为直接评分，`exact` 表示两个端点的概率都可读取，`estimated` 表示至少一个端点的概率需要估计。

## Agent 读取约定

1. 从文件名取得实验名和档位。读取全部 medium 行；合并 low 时只取 B3/B4。Wu 和 Aboody 的 low 表复用了 medium 的 B1/B2；Baker1 low 只含 B3/B4。B1/B2 的 thinking 统一标成 `off`。
2. 将 `trial_id` 按字符串保留。Wu 两项各只有一个目标，读取时可补 `target=help_intention`；其他实验沿用 CSV 中的 `target`。Baker1 场景编号有跳号。
3. 用 `实验名 + trial_id + target + baseline + thinking + sample_id` 标识一次采样。逐题比较时，在前五项相同的组内对 `score` 取均值，再按实验、场景和目标与人类或主模型对齐。保留各任务原量表。

## CSV 与生成脚本

下表供追溯评分来源。命令按原实验环境写，`$S` 代表仓库中 `python/` 目录的绝对路径。Wu 从原始 Wu 数据仓库根目录启动；Aboody 和 Baker 使用已构建任务的主项目。部分脚本仍按原实验机的目录查找依赖，换机复跑需先配置这些路径。下列并发数 4 为示例。阅读已上传的 CSV 无需运行命令。

| CSV | Python 入口及作用 | 生成命令 |
|---|---|---|
| [wu1_medium.csv](wu1_medium.csv) | [wu1_flash_fast.py](python/wu1_flash_fast.py) · 读取 Wu1 帧序列，采样 B1–B4，汇总 24 个场景。 | `python "$S/wu1_flash_fast.py" --through 24 --workers 4` |
| [wu2_medium.csv](wu2_medium.csv) | [wu2_flash_fast.py](python/wu2_flash_fast.py) · 调用 Wu1 快速版，切换到 Wu2 帧序列及独立缓存。 | `python "$S/wu2_flash_fast.py" --through 24 --workers 4` |
| [wu1_low.csv](wu1_low.csv) | [wu_low.py](python/wu_low.py) · 读取 Wu1 medium 的 B1/B2，补采 low B3/B4。 | `python "$S/wu_low.py" --experiment 1 --workers 4` |
| [wu2_low.csv](wu2_low.csv) | [wu_low.py](python/wu_low.py) · 同一入口选择 Wu2，合并对照与 low 评分。 | `python "$S/wu_low.py" --experiment 2 --workers 4` |
| [aboody1_medium.csv](aboody1_medium.csv) | [aboody1_formal_review.py](python/aboody1_formal_review.py) · 对左右场地的知识分别采样 B1–B4，复核评分。 | `python "$S/aboody1_formal_review.py" --run --workers 4` |
| [aboody2_medium.csv](aboody2_medium.csv) | [aboody2_baselines_review.py](python/aboody2_baselines_review.py) · 对海盗知识和地图信息分别采样 B1–B4，复核评分。 | `python "$S/aboody2_baselines_review.py" --run --workers 4` |
| [aboody1_low.csv](aboody1_low.csv) | [aboody_low_1024.py](python/aboody_low_1024.py) · 为两个场地目标采样 low B3/B4，合入已有 B1/B2。 | `python "$S/aboody_low_1024.py" --experiment 1 --run --workers 4` |
| [aboody2_low.csv](aboody2_low.csv) | [aboody_low_1024.py](python/aboody_low_1024.py) · 为两个寻宝目标采样 low B3/B4，合入已有 B1/B2。 | `python "$S/aboody_low_1024.py" --experiment 2 --run --workers 4` |
| [baker1_medium.csv](baker1_medium.csv) | [baker1_finish_medium.py](python/baker1_finish_medium.py) · 读取正式缓存，复核并补齐 73 个场景的三次重复后导出。 | `python "$S/baker1_finish_medium.py" baker1 --run --workers 4` |
| [baker1_low.csv](baker1_low.csv) | [baker1_low_reps3_fixed.py](python/baker1_low_reps3_fixed.py) · 跳过 medium 试跑缓存，调用 low 入口，仅导出 B3/B4。 | `python "$S/baker1_low_reps3_fixed.py" baker1 --run --workers 4` |
| [baker2_medium.csv](baker2_medium.csv) | [baker2_three_continue.py](python/baker2_three_continue.py) · 调用 Baker2 场景脚本，汇总并校验 19 个场景的三次重复。 | `python "$S/baker2_three_continue.py" baker2 --run --workers 4` |

**其余脚本的作用**

- [wu1_flash_aligned.py](python/wu1_flash_aligned.py) 定义对齐的模型参数；[wu1_flash_batch.py](python/wu1_flash_batch.py) 提供 Wu 提示词与取分逻辑；[wu1_b1_b4_flash_pilot.py](python/wu1_b1_b4_flash_pilot.py) 提供接口地址和数值解析函数，正式脚本也会导入。
- [baker1_low_reps3.py](python/baker1_low_reps3.py) 将三次采样流程切换为预算 1024 的 B3/B4；[baker1_resume_s07_rolling.py](python/baker1_resume_s07_rolling.py) 提供 Baker1 的场景输入、单次采样和缓存复用。[baker2_resume_s05_b1_19_rolling.py](python/baker2_resume_s05_b1_19_rolling.py) 为 Baker2 提供对应的输入与采样逻辑。
