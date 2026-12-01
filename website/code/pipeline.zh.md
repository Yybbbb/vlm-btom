# 流程

## 流程图 {#flowcharts}

橙色粗边框的步骤向 VLM 发送请求，圆柱是保存的文件，其余步骤只由代码完成。读图之后的所有请求只含文本，不含图片。

### 完整运行

一个任务的默认运行：先 `run_task <task> --designs format_choice`，再 `infer_mental_states <task>`。

```mermaid
flowchart TB
  classDef vlm stroke:#e07b1f,stroke-width:3px
  classDef file stroke:#3a6fb0,stroke-width:2px

  src[("data/external/ 中的原始发布数据")]:::file
  build["build_aboody_tasks · build_baker_tasks"]
  taskfile[("outputs/tasks/TASK/data.json")]:::file
  load["任务加载器：试次、图片、指导语、<br/>问题、被试评分"]
  src -->|"Aboody、Baker"| build --> taskfile --> load
  src -->|"Wu，直接读取"| load
  sr["固定场景读取器：read_scenes（Aboody、Baker），Wu 在运行中读取"]:::vlm
  load --> sr

  subgraph RT["run_task"]
    direction TB
    alone["仅 VLM：基于图片的强迫选择<br/>frames/forced_choice"]:::vlm
    scene["基于固定读取器场景的强迫选择<br/>scene_text/forced_choice"]:::vlm
    prop["0 · 每个试次提出五种格式"]:::vlm
    readings["1–3 · 每种格式读图三次，校验后转为文本"]:::vlm
    rate["对每份读图文本做强迫选择，<br/>按格式取均值"]:::vlm
    value["chosen_by_value：每个试次选一种格式，<br/>与 everything 的一致度减条目成本"]
    fit["chosen_by_fit：按开发集拟合为全部试次选一种格式，<br/>再开启思考读一次"]:::vlm
    prop --> readings --> rate
    rate --> value
    rate --> fit
  end
  load --> alone
  load --> prop
  sr --> scene

  rtout[("representation/format_choice/FORMAT.json<br/>representation/choices/format_choice.json<br/>ratings.json · summary.md")]:::file
  value --> rtout
  fit --> rtout
  alone --> rtout
  scene --> rtout

  subgraph IM["infer_mental_states"]
    direction TB
    saved["每种格式的有效读图，等权；<br/>逐试次的价值选择；仅 VLM 评分"]
    states["4–5 · 状态与先验，每个任务一次：poles、proposed"]:::vlm
    like["6 · 似然：每份读图一次思考请求"]:::vlm
    bayes["7 · 每份读图的后验，在该格式的读图间混合"]
    resp["8 · 各格式等量混合 → 期望答案"]
    gam["γ = 1，以及在其余开发试次上拟合的 γ"]
    direct["direct_thinking：每份读图开启思考给出数值答案"]:::vlm
    fcmix["读图的强迫选择评分，以相同方式混合"]
    saved --> like
    states --> like --> bayes --> resp --> gam
    saved --> direct
    saved --> fcmix
  end
  rtout --> saved

  score["与被试平均评分比较：<br/>每个问题及合并后的 r 和平均绝对误差"]
  gam --> score
  direct --> score
  fcmix --> score
  imout[("mental_states/states.json · likelihoods.json<br/>ratings.json · summary.md")]:::file
  score --> imout
```

`wu2` 不单独拟合：`chosen_by_fit` 沿用在 `wu1` 上选出的格式。

### 单个试次：组件 0–8

对应 `format_choice/all_formats_mixed` 下的 `bayesian_poles_joint_thinking` 与 `bayesian_proposed_joint_thinking` 两行。

```mermaid
flowchart TB
  classDef vlm stroke:#e07b1f,stroke-width:3px

  pics["试次图片"]
  task["任务指导语与问题"]
  task --> c0
  pics --> c0
  pics --> c1

  subgraph PER["五种格式各自进行：positions、grid、scene_graph、predicates、everything"]
    direction TB
    c0["0 · 根据图片和问题、开启思考提出格式<br/>对象、条目、共享坐标系；最多 12 个条目（everything 为 30），<br/>其中最多 6 个计算条目；去除答案词汇；最多尝试 3 次"]:::vlm
    c1["1 · 读图三次，按格式从图片填值<br/>温度 0.7，种子 0–2"]:::vlm
    c2["2 · 结构检查：类型、形状、坐标边界；<br/>一次纠正重试；计算条目在受限执行器中运行"]
    c3["3 · 有效读图转为文本，等权"]
    c6["6 · 似然：每份读图一次思考请求，评判所有状态<br/>very unlikely … very likely = 0.05 … 0.95"]:::vlm
    c7["7 · 每份读图的后验 ∝ 先验 × (似然 / 最大值)^γ，<br/>在该格式的读图间混合"]
    c0 --> c1 --> c2 --> c3 --> c6 --> c7
  end

  task --> c45["4–5 · 状态与先验，每个任务一次，只依据指导语和问题<br/>poles：每个问题的低端与高端，先验各 ½<br/>proposed：2–10 个联合状态，先验由 VLM 给出，或取等先验"]:::vlm
  c45 --> c6
  c7 --> c8["8 · 可用格式等量混合；<br/>期望量表答案；分布类问题归一化"]
  c8 --> out["γ = 1 的预测，以及在其余开发试次上从 {1, 2, 4, 8, 16} 拟合 γ 的预测"]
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
