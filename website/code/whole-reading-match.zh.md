# 整份读法匹配（A/B 检查）

消融 `whole_reading_match`（[读法权重](reading-weights.zh.md#weights)），由 `run_ablations_0_3` 在主模型已保存的读法上运行（`src/vlmbtom/ablations_0_3/whole_reading_match.py`），在已运行的规则检查和图像一致性之后。每份读法一道选项题，不带思考：它从第一个输出 token 读答案字母（只输出一个 token），因此不能思考。

| 请求 | 输入（按顺序） | 问题 | 回答 |
| --- | --- | --- | --- |
| 每份读法两个，每种选项顺序一个 | 指导语文字（不含图片）；读取该读法时所用的图片，与[图像一致性](picture-agreement.zh.md)相同；整份读法，与[规则检查](rule-check.zh.md)中所示相同 | “Does the description match the pictures?”，选项先为 A. Yes、B. No，再为 A. No、B. Yes；系统消息“Reply with only the letter of your answer and nothing else.”；输出一个 token，取前 5 个对数概率 | 与参与者问题的读法相同（[测量方式](scoring.zh.md#readouts)）：每种顺序内两个字母的概率归一化为和 1，再对两种顺序取平均。w = P(Yes)。 |

| 设置 | 取值 |
| --- | --- |
| 字母缺失 | 任一顺序中某个字母不在前 5 个对数概率中，该读法就没有结果，与参与者问题相同。 |
| 检查哪些读法 | 每个试次的每份有效读法（[读法权重](reading-weights.zh.md#weights)）。 |
| 请求数 | 每份读法两个。各任务合计见[请求](reading-weights.zh.md#requests)。 |
| `ablations_0_3/whole_reading_match/checks.json` | 逐试次、按格式：每份读法的 P(Yes)，或 null 及原因。 |
| `ablations_0_3/diagnostics.json` | `invalid_whole_reading_match`：某份读法的问题传输失败，或有字母缺失（附字母上的平均概率质量和各顺序中缺失的选项）。 |
