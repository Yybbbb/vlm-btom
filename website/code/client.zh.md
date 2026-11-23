# VLM 客户端与配置

在项目根目录的 `.env` 或环境变量中设置 `VLM_BASE_URL`（托管 API 或自建 GPU 服务器的基础地址）和 `VLM_MODEL`（服务器提供的模型名）。需要 Bearer 认证时再设置 `VLM_API_KEY`。环境变量优先。

## 请求

`VLMClient.chat` 将 `VLMClient.model_id` 给出的模型名和消息发送至 `/chat/completions`。默认参数为 `temperature=0`、`seed=0` 和 `enable_thinking=False`。需要推理时，将 `enable_thinking` 设为 `True`，并在请求体顶层传入 `thinking_budget`。

| 方法 | 请求与结果 |
| --- | --- |
| `text` | 图片放在提示文字之前，多帧图片依次编号，返回回答文本。 |
| `json` | 传入 `response_format={"type":"json_object"}`，将回答解析为 JSON。默认输出上限为 1,024 个 token。 |
| `score_options` | 为 2 至 20 个选项依次分配字母，设置 `logprobs=True` 和 `top_logprobs=5`，只生成一个答案 token。 |

每轮轮换中，客户端先去掉候选 token 两端的空白，再取每个选项字母对应的最高概率。若有字母未出现在五个候选中，就将剩余概率均分给这些字母，每个字母所得不超过返回的最小概率。客户端记录缺失的选项名称，在每轮内归一化，按初始选项顺序对齐后求平均。选项总权重为零时会报错。

## 图片与回复缓存

每张图片的 `min_pixels` 等于 `VLM_IMAGE_MIN_TOKENS × 1024`。若该下限超过 2,621,440 像素，客户端也将 `max_pixels` 设为该值。通用客户端的用量计数取自服务端，缺失字段按零计。

`request_key` 将配置中的模型名和完整请求体按键排序，序列化为 JSON 后计算 SHA-256。提示文字、图片字节、像素限制、采样种子或推理参数有变化，缓存键也随之改变。`ResponseCache.put` 在 SQLite 中保留每个键的首条回复，重放时由 `ResponseCache.get` 读取。

不同接口或账号若使用同一模型名及请求体，可命中同一缓存回复。要隔离部署，请使用不同的 `VLM_CACHE` 路径。

`ordered_map` 在客户端的并发上限内同时处理独立请求，按输入顺序返回结果。同时发出的相同请求共用一条回复。仅使用缓存时按顺序读取，缺少回复会引发 MissingCachedRequest。

| 用量统计 | 行为 |
| --- | --- |
| 用量统计 | 回复保留 `usage.prompt_tokens_details.cached_tokens`。汇总中的 `cached_tokens` 包含重放用量，`live_tokens` 仅统计新回复。 |

[连接、图片与缓存设置](../setup.zh.md)

## 请求失败

| 异常 | 含义 |
| --- | --- |
| `ConnectionError` | 无法连接，请检查网络和接口地址。 |
| `TimeoutError` | 单次尝试超过 `VLM_TIMEOUT_S` 指定的时限。 |
| HTTP 请求被拒时的 `RuntimeError` | 收到 HTTP 429 后最多重试三次，分别等待 1、2、4 秒。其他拒绝响应立即报错。错误信息含状态码与响应详情，其中的密钥会被遮盖。 |

图片基线预检汇总缺失顺序后停止。默认双设计开发集重放发现单格式摘要时，可能先重新生成单设计结果。直接诊断不含打印的 live_tokens 或独立基线客户端计数。cached_tokens 是服务端报告的缓存输入，包括重放的用量。格式 JSON 请求超时或 HTTP 400 含 `Model output became abnormal while generating a JSON response` 时，保存为校验错误。后续即使允许运行实时请求，命中该错误也会直接重现。错误键包含模型、内容、参数和图片最小尺寸，同一数据库可跨主机命中。
