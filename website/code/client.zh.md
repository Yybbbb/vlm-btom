# VLM 客户端与配置

在项目根目录的 `.env` 或环境变量中设置 `VLM_BASE_URL`（托管 API 或自建 GPU 服务器的基础地址）和 `VLM_MODEL`（服务器提供的模型名）。需要 Bearer 认证时再设置 `VLM_API_KEY`。环境变量优先。

## 请求

`VLMClient.chat` 将 `VLMClient.model_id` 给出的模型名和消息发送至 `/chat/completions`。每个请求都在请求体顶层带上下列采样设置；调用时设置其中任一项会在发送前报错。其他默认参数为 `seed=0` 和 `enable_thinking=False`；重复采样各自传入种子。需要推理时，将 `enable_thinking` 设为 `True`，并在请求体顶层传入 `thinking_budget`。

| 字段（`SAMPLING_PARAMETERS`） | 取值 |
| --- | --- |
| `temperature` | 0.7 |
| `top_p` | 0.8 |
| `top_k` | 20 |
| `min_p` | 0 |
| `presence_penalty` | 1.5 |
| `repetition_penalty` | 1.0 |

已保存的服务 API 笔记没有记载 `top_p`、`top_k`、`min_p`、`presence_penalty` 和 `repetition_penalty`。服务是否接受请求体顶层的这些字段，以及它们是否影响返回的对数概率，均未确认。

| 方法 | 请求与结果 |
| --- | --- |
| `text` | 提示可以是文字（图片作为编号帧放在前面），也可以是文字与 `Picture` 片段的列表，按顺序发送，每张图片跟在其标签之后；动图按全部帧发送并逐帧标注。返回回答文本。 |
| `json` | 传入 `response_format={"type":"json_object"}`，将回答解析为 JSON。默认输出上限为 1,024 个 token。 |
| `score_options` | 为 2 至 20 个选项依次分配字母，设置 `logprobs=True` 和 `top_logprobs=5`，只生成一个答案 token。项目中每道选项题都按 `OPTION_ROTATIONS`（2）种循环顺序提问并取平均。 |

每轮轮换中，客户端先去掉候选 token 两端的空白，再取每个选项字母对应的最高概率。若有字母未出现在五个候选中，就将剩余概率均分给这些字母，每个字母所得不超过返回的最小概率，并将结果标为未完整覆盖、记录缺失的选项名称。客户端在每轮内归一化，按初始选项顺序对齐后求平均。选项总权重为零时会报错。服务最多返回五个候选，因此超过五个选项的答案永远无法完整覆盖。被试问题的答案未完整覆盖时记为缺失并计数，绝不填补；固定读图器使用这一均分估计（`baker1` 物体裁图有七个标签）。关键步骤问题使用 `bound_missing=True`，此时每个缺失字母取返回的最小概率（第五高），即其上界。服务文档没有说明返回的对数概率是在 temperature、`top_p` 和 `top_k` 之前还是之后取得。

## 图片与回复缓存

每张图片的 `min_pixels` 等于 `VLM_IMAGE_MIN_TOKENS × 1024`。若该下限超过 2,621,440 像素，客户端也将 `max_pixels` 设为该值。通用客户端的用量计数取自服务端，缺失字段按零计。

`request_key` 将配置中的模型名和完整请求体按键排序，序列化为 JSON 后计算 SHA-256。提示文字、图片字节、像素限制、采样设置、种子或推理参数有变化，缓存键也随之改变。`ResponseCache.put` 在 SQLite 中保留每个键的首条回复，重放时由 `ResponseCache.get` 读取。

不同接口或账号若使用同一模型名及请求体，可命中同一缓存回复。要隔离部署，请使用不同的 `VLM_CACHE` 路径。

`ordered_map` 在客户端的并发上限内同时处理独立请求，按输入顺序返回结果。同时发出的相同请求共用一条回复。仅使用缓存时按顺序读取，缺少回复会引发 MissingCachedRequest。

| 用量统计 | 行为 |
| --- | --- |
| 用量统计 | 回复保留 `usage.prompt_tokens_details.cached_tokens`。汇总中的 `cached_tokens` 包含重放用量，`live_tokens` 仅统计新回复。 |

[连接、图片与缓存设置](../setup.zh.md)

## 请求失败

| 错误 | 处理 |
| --- | --- |
| 超过 `VLM_TIMEOUT_S` | 传输尝试，立即重发 |
| HTTP 400 含 `Model output became abnormal while generating a JSON response`（服务中止了 JSON 生成） | 传输尝试，立即重发 |
| HTTP 500、502、503 或 504 | 传输尝试，等待后重发 |
| 发送或读取（含错误响应体）时连接中断：`ssl.SSLError`（证书验证失败除外）、`ConnectionResetError`、`BrokenPipeError`、`http.client.RemoteDisconnected` 或 `http.client.IncompleteRead`，直接抛出或作为 `URLError` 的原因 | 传输尝试，等待后重发 |
| HTTP 429 | 最多重试三次，分别等待 1、2、4 秒，之后 `RuntimeError`：命令停止 |
| 其他 HTTP 状态码 | `RuntimeError`，含状态码与响应详情，其中的密钥会被遮盖：命令停止 |
| 其他 `URLError` 原因（连接被拒、域名解析失败、证书验证失败） | `ConnectionError`“VLM server not reachable”：命令停止。请检查网络和接口地址。 |
| 其他直接抛出的网络错误，如 `ConnectionAbortedError` 或 `http.client.BadStatusLine` | 以原类型抛出：命令停止 |

传输尝试每次发送相同的请求，不论失败种类如何组合，共 `TRANSPORT_ATTEMPTS`（3）次。需要等待时，第一次失败后等待 1 秒，第二次失败后等待 2 秒。三次都失败时，客户端抛出 `TransportFailure`，其原因逐次写明失败种类，如 `HTTP 500 from the service` 或 `connection dropped (SSLError)`，不含 HTTP 响应详情、密钥、服务地址或主机名。缓存记录该失败，仅缓存重放会重现。调用方将该项记为缺失并计数，不会作为错误反馈给模型。

图片基线预检汇总缺失顺序后停止。直接诊断不含打印的 live_tokens 或独立基线客户端计数。cached_tokens 是服务端报告的缓存输入，包括重放的用量。实时运行会重新发送已记录传输失败的请求；若得到回复，重放时以回复为准。
