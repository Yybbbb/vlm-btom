# 图像一致性（组件 3）

消融 `picture_agreement`（[读法权重](reading-weights.zh.md#weights)），由 `run_ablations_0_3` 在主模型已保存的读法上运行（`src/vlmbtom/ablations_0_3/picture_agreement.py`），两者都运行时在规则检查之后。读法中每个已确定的取值都成为一条编号的断言；VLM 思考后对照该试次的图片，对每条断言明确回答“yes”或“no”。

| 请求 | 输入（按顺序） | 要求 | 有效回复 |
| --- | --- | --- | --- |
| 每份有断言的读法一次 | 指导语文字（不含图片）；读取该读法时所用的图片，标注和说明文字与读取请求相同（每一帧标为 Frame t，`baker1` 另有问题图）；“Picture t means the picture labelled Frame t”；各对象及其识别线索、坐标系及其描述，以及每个被断言条目的名称、类型、定义和自身的坐标约定；编号的断言 | 对每条断言，图中能看出所说内容时答“yes”，否则答“no”：关于图 t 的断言对照该图，其他断言对照全部图片。`{"answers":["..."]}` | 每条断言一个回答，按顺序，只能是 `yes` 或 `no` |

| 读法中的取值 | 断言 | 断言文字 |
| --- | --- | --- |
| 逐图记录的条目，每图一项 | 该项已确定的每张图各一条 | `In picture t, <entry> is <value>.` |
| 集合；以及项数不等于图片数的逐图取值 | 每个已确定的项一条（空集合没有断言） | `Item k of K in <entry> is <value>.` |
| 单个取值 | 一条，对照全部图片判断 | `<entry> is <value>.` |
| 未确定的取值或项 | 无 | |

取值按 JSON 书写，与读法文本相同。没有断言的读法不发请求：v = n = 0，因此 w = 1。

| 设置 | 取值 |
| --- | --- |
| 思考 | 预算 8,000（`PICTURE_AGREEMENT_THINKING_BUDGET`），`max_tokens` 8,256（预算 + 256），因此回复可用 8,256 个 token（[请求](reading-weights.zh.md#requests)）。估计的最大回复为 267 条断言（2026-12-01 之前保存的运行中的一份 `wu2` 读法，按全部帧放大），共 1,882 个 JSON 字符，约 1,000 个 token；即使每个字符算一个 token，也可容纳 1,177 条断言。集合没有项数上限。JSON 回复；回复无效时可纠正一次。传输失败不纠正。 |
| 检查哪些读法 | 每个试次的每份有效读法（[读法权重](reading-weights.zh.md#weights)）。 |
| 请求数 | 每份有断言的读法一个，每个至多纠正一次。各任务合计见[请求](reading-weights.zh.md#requests)。 |
| `ablations_0_3/picture_agreement/checks.json` | 逐试次、按格式：每份读法的断言和回答、v 和 n，或没有回答的原因。 |
| `ablations_0_3/diagnostics.json` | `invalid_picture_agreement`：某份读法的回复纠正后仍无效，或传输失败。 |
