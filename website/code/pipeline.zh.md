# 流程

## 模型如何工作 {#flowcharts}

对每个试次，模型先得到关于主体心理状态的后验，再以该后验下的期望答案作为每个问题的预测评分。橙色粗边框的步骤由 VLM 提供，其余步骤由计算得出。

```mermaid
flowchart TB
  classDef vlm stroke:#e07b1f,stroke-width:3px

  pics["试次图片"]
  task["任务指导语、问题及其答案量表"]

  subgraph F["五种格式各自进行：positions、grid、scene graph、predicates、everything"]
    direction TB
    c0["0 · 格式：本试次要记录的对象与条目，<br/>依据图片、指导语和问题设计；<br/>不得使用答案量表中的词"]:::vlm
    c1["1 · 三次读图：读取条目的取值，<br/>只依据图片和格式"]:::vlm
    c2["2 · 检查：违反所声明类型或坐标系的取值记为未确定；<br/>计算条目由读取的取值算出"]
    c3["3 · 每份有效读图写成文本，权重相等"]
    c6["6 · 给定一份读图，所观察行为在每个状态下的似然；<br/>只含文本；very unlikely … very likely → 0.05 … 0.95"]:::vlm
    c7["7 · 每份读图的后验 ∝ 先验 × (似然 ÷ 最大似然)^γ；<br/>后验按权重在各读图间平均"]
    c0 --> c1 --> c2 --> c3 --> c6 --> c7
  end

  c45["4–5 · 心理状态与先验，每个任务一次，只含文本<br/>poles：每个问题的低端与高端，先验各 ½<br/>proposed：2–10 个联合状态，各带先验和每个问题的答案；<br/>或同一组状态取等先验"]:::vlm
  gam["γ = 1，或在 {1, 2, 4, 8, 16} 中选出<br/>在被预测试次以外的开发试次上拟合最好的 γ"]
  c8["8 · 可用格式的后验以等量平均；<br/>预测评分 = 该后验下的期望答案；<br/>分布类问题归一化为和为一"]
  out["该试次的预测评分"]

  pics --> c0
  task --> c0
  pics --> c1
  task --> c45 --> c6
  gam -.-> c7
  c7 --> c8 --> out
```

## 运行顺序

`vlmbtom.commands.run_task`

[表征设计](representation.zh.md)

| 阶段 | 格式选择 |
| --- | --- |
| 提案 | 按试次、按格式独立提案，结构错误最多尝试三次 |
| 读图与评分 | 用四种精简格式及 everything 分别读图、校验、仅按有效记录文本强迫选择并等权平均 |
| 单格式对照 | 逐试次按与 `everything` 的一致性及条目成本选出对照格式。另比较各格式的开发集拟合，逐试次留一选择，全样本胜者另做一次思考读图 |
| 运行 | 可用 `--designs format_choice` 或 `--designs quantity_code` 单独运行一种设计，默认两种都运行 |

| 工具 | 默认输入 |
| --- | --- |
| `forced_choice` | 图片基线默认仅读缓存。场景文本及各候选文本按运行的缓存设置评分。 |

任务运行器保存直接评分。量函数设计逐试次计算每题各可用提案评分的平均值。

两次运行使用同一模型。准备好读图输入后，先生成格式选择、评分和读法，再运行推断。用任务标识替换 `<task>`。

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --scenes reader --designs format_choice --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

| 已保存读法的处理阶段 | 输入与输出 |
| --- | --- |
| 预测 | 先在每个格式内混合读法后验，再给每个可用格式等权。单格式对照采用已保存的直接评分选择。等先验对照复用提案状态及似然。 |
| 直接评分对照 | 混合已保存的直接评分，或对每份文本思考后给出数值。两者使用相同的读法和格式权重。 |
| 拟合与评测 | 各贝叶斯行报告 γ = 1 与拟合 γ。开发集逐试次留一，留出集按全部开发试次拟合。逐题及合并比较模型与被试均值，报告覆盖率；Wu 另按红球是否成功分组。 |
| 检查中间结果 | `states.json` 保存状态、先验及各状态的量表答案；`likelihoods.json` 保存按格式、试次、状态组和读法排列的判断。`direct_thinking.json` 的 readings 按格式和 ids 对齐，每份读法保存 [答案, 错误]。`coverage.json` 列出各试次缺失的格式及汇总次数。 |
| 复核选择 | `choices.json` 将试次 ID 映射到保存的格式选择；`sharpness.json` 为各贝叶斯行按试次顺序保存拟合 γ。 |

推断读取 `representation/choices/format_choice.json`，结果写入 `outputs/models/<model>/<task>/mental_states/`。`--ratings-file` 仅覆盖基线评分。 用 `--candidates` 和 `--proposed-candidates` 限定格式。两个程序都把 `--trials` 子集单独写入 `subsets/<所选试次的哈希值>/`。推断可用 `--output-dir` 指定输出根目录。

## VLM 输入 {#inputs}

| 输入 | VLM 收到的内容 |
| --- | --- |
| `frames` | 图注与等距抽帧：Wu 最多 12 张，`baker1` 最多 8 张，其余 1 张。 |
| `scene_text` | 选中场景的文字描述。 |
| `<design>/<candidate>` | 该候选在本试次的文字表征。 |
| `frames+quantity_code` | 可选。刺激图片，随后附上入选的候选文本。 |

## 场景来源

| `--scenes` | 场景 | 写入目录 |
| --- | --- | --- |
| `reader`（默认） | Wu 直接读帧，其余任务读取任务读图器保存的场景。 | `outputs/models/<model>/<task>/` |
| `truth` | 试次真值；海盗任务使用图片坐标。 | `outputs/models/<model>/<task>/truth_scenes/` |

| 模块 | 入口 | 输入 → 输出 |
| --- | --- | --- |
| `results.py` | `load_representations(task, source, *, format_candidates)` | 按试次返回有效格式读法、直接评分及被淘汰的尝试。 |
| `results.py` | `save` | 先写完整 JSON 再替换旧文件，防止只写一半；正负无穷存为字符串。 |

[命令与输出文件内容](../experiments.zh.md)
