# 模型编写的测量函数

| 步骤 | 输入与计算 |
| --- | --- |
| 提案 | 模型阅读实验说明、问题、量表和任务专属 Python 接口。每份提案列出最多八个标量的名称、含义和算法。五份提案的种子为 0–4，温度依次为 0、0.7、0.7、0.7、0.7。 |
| 实现 | 每个定义生成一个函数，种子与温度均为零。列清单和写函数的思考预算及首答上限分别为 8000 和 2500 tokens。 |
| 补全与修复 | 截断或无效的 JSON 触发一次带思考笔记的无思考补全，输出上限分别为 2500 和 1500。函数最多尝试三次，修复提示包含前次代码和错误。 |
| 验证与执行 | 子进程在开发场景上检查函数，每个场景限时五秒。允许导入 math、itertools、collections。非空返回值须全为数值或全为布尔值，可部分为 None，至少一次有定义。评分时各场景独立执行。 |
| 评分 | 强制选择以名称、数值和含义组成的文本为输入。逐试次逐问题平均五份提案的可用评分，记录被排除的提案。开发集选择另行报告。Wu 2 复用 Wu 1 的提案。 |

## Wu 1 / Wu 2

| 类 | 可读属性 | 可调用方法 |
| --- | --- | --- |
| World | `width`, `height`, `n_frames`, `star`, `red`, `blue`, `boxes`, `held`, `walls`, `time_left`, `result` | `neighbors(cell, blocked=())`, `shortest_path(start, target, blocked=())`, `distance(start, target, blocked=())` |

## Aboody 1

| 类 | 可读属性 | 可调用方法 |
| --- | --- | --- |
| World | `left`, `right`, `chosen` | `distance(a, b)` |
| Field | `entrance`, `eggs`, `prize` | — |

## Aboody 2

| 类 | 可读属性 | 可调用方法 |
| --- | --- | --- |
| World | `width`, `height`, `land`, `beach`, `ship`, `map`, `fetched_map` | `distance(a, b)` |

## Baker 1

| 类 | 可读属性 | 可调用方法 |
| --- | --- | --- |
| World | `width`, `height`, `buildings`, `spots`, `trucks`, `path`, `eating` | `sees(t, cell)`, `distance(start, target)` |

## Baker 2

| 类 | 可读属性 | 可调用方法 |
| --- | --- | --- |
| World | `cells`, `entrance`, `spots`, `path`, `all_carts_open` | `sees(start, cell)`, `distance(start, target)` |
