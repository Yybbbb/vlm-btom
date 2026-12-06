# 六项社会推理实验的直接 VLM 基线

本目录提供六项实验的逐次评分，用来回答一个问题：给同一个视觉语言模型看场景并直接提问，它对人物意图、知识、欲望或信念的判断与人类有多接近？团队可以用这些预测与 VLM-BToM 的逐题预测配对比较。本贡献包括六套任务的输入与量表对齐、四种基线的重复采样、A/B 选项换序、答案 token 取分、失败样本复核，以及最终 CSV 的整理。

**给读取本目录的 Agent：** 下表列出全部 11 个 CSV。每行数据代表一个场景中一个评分目标在一种基线下的一次有效采样。读取时保留原始量表，先在同一评分目标内汇总重复，再与人类或主模型对齐。仅做数据分析时无需调用模型。

## 文件索引

“评分点”按场景 × 目标计数。“重复”是每个评分点在每种基线下的采样次数。medium 文件均含 B1–B4。

| 任务 | 场景 × 每场景目标 = 评分点 | 重复 | medium 文件及行数 | low 文件及行数 |
|---|---:|---:|---|---|
| Wu1 | 24 × 1 = 24 | 20 | [wu1_medium.csv](wu1_medium.csv) · 1,920 | [wu1_low.csv](wu1_low.csv) · 1,920 |
| Wu2 | 24 × 1 = 24 | 20 | [wu2_medium.csv](wu2_medium.csv) · 1,920 | [wu2_low.csv](wu2_low.csv) · 1,920 |
| Aboody1 | 19 × 2 = 38 | 20 | [aboody1_medium.csv](aboody1_medium.csv) · 3,040 | [aboody1_low.csv](aboody1_low.csv) · 3,040 |
| Aboody2 | 18 × 2 = 36 | 20 | [aboody2_medium.csv](aboody2_medium.csv) · 2,880 | [aboody2_low.csv](aboody2_low.csv) · 2,880 |
| Baker1 | 73 × 6 = 438 | 3 | [baker1_medium.csv](baker1_medium.csv) · 5,256 | [baker1_low.csv](baker1_low.csv) · 2,628，仅 B3/B4 |
| Baker2 | 19 × 6 = 114 | 3 | [baker2_medium.csv](baker2_medium.csv) · 1,368 | 未提供 |

Wu 和 Aboody 的 low 表已带入 medium 文件中相同的 B1/B2 对照。合并两档时只保留一份对照。Baker1 如需完整的 low 对照表，从 medium 取 2,628 行 B1/B2，再加 low 文件的 2,628 行 B3/B4。Baker2 可用于补充分析；团队主模型结果文档的五任务主表只覆盖前五项。本目录未提供 high 数据。

## 每个场景具体评什么

| 任务 | 模型看到的内容和评分目标 | 原始量表与方向 |
|---|---|---|
| Wu1 | 按时间顺序读取红、蓝玩家的互动帧。每个场景只问一个问题：蓝色玩家意图帮助还是阻碍红色玩家到达星星？ | 0 = 明确想阻碍，100 = 明确想帮助 |
| Wu2 | 同样判断蓝方对红方的意图，场景换成需要递归推理的互动。两项 Wu 使用相同问题和评分方向。 | 0–100，高分偏向帮助 |
| Aboody1 寻蛋 | 根据 Sarah 选择哪片场地，分别推断她**选择前**对左侧奖品蛋位置的了解程度（`left_knowledge`），以及对右侧的了解程度（`right_knowledge`）。 | 两项各自 0–100，从完全不知道到确切知道；左右两分独立 |
| Aboody2 寻宝 | 根据海盗前往地图、海滩的路线，分别回答海盗原先对宝藏位置知道多少（`pirate_knowledge`），以及海盗认为地图能提供多少位置信息（`map_knowledge`）。 | 两项各自 0–100。后一项的两端是“认为地图为空白”和“认为地图精确标出宝藏” |
| Baker1 餐车 | 结合行动路径和问题图，评价人物对三种餐车的喜爱程度（`desire_korean`、`desire_lebanese`、`desire_mexican`）；再回到**动画开始时**，评价人物认为问号处是黎巴嫩餐车、墨西哥餐车或没有餐车的可能性（`belief_lebanese`、`belief_mexican`、`belief_none`）。 | 每项原始评分 1–7。欲望高分表示更喜欢，信念高分表示当时认为该情况更可能。保留正式清单的 73 个场景 ID，编号有跳号 |
| Baker2 餐车布局 | 对同一路径分别展示 6 种候选布局，逐一评价该布局为真的可能性。`north_X_west_Y_east_Z` 依次指定北、西、东的餐车，XYZ 遍历 ABC 的 6 种排列。例如 `north_C_west_B_east_A` 表示北 C、西 B、东 A。 | 每个布局各自 0–10，0 = 明确不成立，5 = 可能，10 = 明确成立。布局里的车名 A/B/C 与回答选项 A/B 是两套标签 |

## B1–B4 如何产生分数

模型为阿里云百炼北京区的 `qwen3.8-flash`。每次请求对应一个场景、一个目标、一个基线和一个采样编号。模型读取该任务的指导语、视觉材料和问题。四种基线由两个开关组合而成。

| 基线 | thinking | 模型的作答方式 | CSV 的 score |
|---|---|---|---|
| B1 | 关 | 在原量表直接给数值 | 解析最终数值 |
| B2 | 关 | 在高、低端点之间选 A/B | 读取作答位置的 A/B token 概率并映射到原量表 |
| B3 | 开 | 思考后在两个端点之间选 A/B | 与 B2 使用相同的端点映射 |
| B4 | 开 | 思考后在原量表直接给数值 | 解析最终数值 |

正式对齐版中，low 和 medium 分别使用 `thinking_budget=1024`、`16000`，仅作用于 B3/B4。B1/B2 的 temperature、top_p、presence_penalty 分别为 0.7、0.8、1.5，B3/B4 对应 1.0、0.95、0。共同设置为 top_k=20、min_p=0、repetition_penalty=1.0。因此，跨 thinking 开关的对比也包含团队为该条件设定的采样参数差异。

**选项换序。** B2/B3 的奇数次把量表高端放在 A，偶数次放在 B。Wu 和 Aboody 的 20 次为 10＋10；Baker 的 3 次为 2＋1。CSV 的 score 已换算为同一方向，高分始终表示更接近高端点。若要求两个呈现方向严格等权，先按方向各自求均值再对两者取平均，并注明使用了方向等权；对 Baker，这与直接平均三次采样可能不同。

**取分举例。** 在最终答案字母所在的同一 token 位置读取 top-5 logprobs。若 A/B 均可见，将各自的 logprob 取指数得到权重，高端权重除以两个权重之和得到 `p_high`。端点分数为 `下限 + (上限 − 下限) × p_high`。例如 Baker1 的 A 为“非常可能”、B 为“非常不可能”，即使模型选了 B，若 A 的归一化概率为 0.1919，最终分数仍为 1 + 6 × 0.1919 ≈ 2.15。

## CSV 字段与质量标记

| 字段 | 读取约定 |
|---|---|
| `trial_id` | 当前实验的场景键。按字符串读取，以保留原 ID；跨实验连接时同时使用任务名 |
| `target` | 场景内的问题标签，见任务表。Wu 文件没有这一列，读取示例为它补上统一标签 `help_intention` |
| `baseline`、`sample_id` | 基线及该基线下从 1 开始的重复编号。失败重试沿用同一编号 |
| `help_label` / `high_label` | Wu 用前者表示“帮助”对应的选项，另四项用后者表示高端选项。B1/B4 留空 |
| `score` | 已统一方向的原量表数值。B2/B3 可为小数；用于评估时保留精度 |
| `status` | `direct` 为 B1/B4 直接评分；`exact` 为在该答案位置读全两个端点；`estimated` 为候选缺失时的估计分 |
| `missing_options` | 记录缺失的端点字母；无缺失时为空。它描述候选分数的可见性 |

`estimated` 的规则是在概率空间中，为每个缺失端点分配“top-5 中最小返回概率”和“剩余概率质量按缺失端点数均分”两者中的较小值，再执行同一端点归一化。原表保留估计行。复核时可按基线报告估计占比，并在仅保留 `direct` 和 `exact` 的数据上重算指标，注明实际覆盖数。直接评分取正常结束且有明确最终数值的回答；截断且无最终答案的尝试进入复核或补采。一次采样对应一个正式分数。

## Agent 读取示例

以下代码在本 README 所在目录执行，依赖 pandas。它统一两种表头，将复用的 B1/B2 只读一次，并生成可与真人或主模型结果连接的逐题均值。

```python
from pathlib import Path
import pandas as pd

root = Path(".")
files = {
    "wu1": ("medium", "low"), "wu2": ("medium", "low"),
    "aboody1": ("medium", "low"), "aboody2": ("medium", "low"),
    "baker1": ("medium", "low"), "baker2": ("medium",),
}
parts = []
for task, budgets in files.items():
    for budget in budgets:
        df = pd.read_csv(root / f"{task}_{budget}.csv",
                         dtype={"trial_id": str}, keep_default_na=False)
        if task.startswith("wu"):
            df = df.rename(columns={"help_label": "high_label"})
            df["target"] = "help_intention"
        if budget == "low":
            df = df.loc[df["baseline"].isin(["B3", "B4"])].copy()
        df["task"] = task
        df["thinking"] = df["baseline"].map({
            "B1": "off", "B2": "off", "B3": budget, "B4": budget
        })
        parts.append(df)

samples = pd.concat(parts, ignore_index=True)
point = ["task", "trial_id", "target", "baseline", "thinking"]
assert not samples.duplicated(point + ["sample_id"]).any()
per_target = (samples.groupby(point, as_index=False)
              .agg(prediction=("score", "mean"), n=("score", "size"),
                   n_estimated=("status", lambda s: s.eq("estimated").sum())))
expected_n = per_target["task"].map({
    "wu1": 20, "wu2": 20, "aboody1": 20, "aboody2": 20, "baker1": 3, "baker2": 3
})
assert per_target["n"].eq(expected_n).all()
```

**对齐团队主结果时**，用 `task + trial_id + target` 配对同一评分点，并分别报告各基线和 thinking 条件。Baker1 的欲望与信念各有 219 个评分点，分开报告；CSV 中两组均保留 1–7 原分。与团队的信念概率指标比较前，按主模型评估代码在每个场景内对三项信念使用同一归一化，再计算相关或误差。重复采样数用于估计同一评分点的模型表现，不能当作独立场景数。主模型范围、指标及原论文参照见[团队实验结果](https://github.com/Yybbbb/CogAI-final-project/blob/main-model/docs/VLM-BToM_实验结果.md)。
