# VLM 客户端与配置

在项目根目录的 `.env` 或环境变量中设置 `VLM_BASE_URL`（托管 API 或自建 GPU 服务器的基础地址）和 `VLM_MODEL`（服务器提供的模型名）。需要 Bearer 认证时再设置 `VLM_API_KEY`。环境变量优先。

## 请求

`VLMClient.chat` 将 `VLMClient.model_id` 给出的模型名和消息发送至 `/chat/completions`。每个请求都在请求体顶层带上下列采样设置；调用时设置其中任一项会在发送前报错。每个请求在某次运行的某个位置上发出，种子为 `request_seed(run, position)`（见[运行、位置与回复缓存](#runs-positions-and-the-reply-cache)）；调用时自行传入种子会被拒绝，重复采样各在自己的位置上发出。`enable_thinking` 默认取全局开关 `VLM_THINKING`（未设为 1 时关闭）。开思考时在请求体顶层发送该调用的 `thinking_budget`（默认 `DEFAULT_THINKING_BUDGET`，262,144），关闭时不发送。服务的上限（2026-12-06 探测）为 `max_tokens` 131,072（`MAX_OUTPUT_TOKENS`）和 `thinking_budget` 262,144（`MAX_THINKING_BUDGET`），开不开思考都一样，且推理 token 不计入 `max_tokens`；客户端的默认值即为这两个上限。`score_options` 始终发送 `enable_thinking=False`，因为它从第一个输出 token 读字母概率。开思考的消融自行设置 `enable_thinking=True`。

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
| `json` | 传入 `response_format={"type":"json_object"}`，将回答解析为 JSON。默认输出上限为 131,072 个 token（`JSON_OUTPUT_TOKENS`，即服务的上限）。 |
| `score_options` | 为 2 至 20 个选项依次分配字母，设置 `logprobs=True` 和 `top_logprobs=5`，只生成一个答案 token。项目中每道选项题都按 `OPTION_ROTATIONS`（2）种循环顺序提问并取平均。 |

每轮轮换中，客户端先去掉候选 token 两端的空白，再取每个选项字母对应的最高概率。若有字母未出现在五个候选中，就将剩余概率均分给这些字母，每个字母所得不超过返回的最小概率，并将结果标为未完整覆盖、记录缺失的选项名称。客户端在每轮内归一化，按初始选项顺序对齐后求平均。选项总权重为零时会报错。服务最多返回五个候选，因此超过五个选项的答案永远无法完整覆盖。被试问题的答案未完整覆盖时记为缺失并计数，绝不填补；固定读图器使用这一均分估计（`baker1` 物体裁图有七个标签）。关键步骤问题使用 `bound_missing=True`，此时每个缺失字母取返回的最小概率（第五高），即其上界。服务文档没有说明返回的对数概率是在 temperature、`top_p` 和 `top_k` 之前还是之后取得。

## 图片

每张图片的 `min_pixels` 等于 `VLM_IMAGE_MIN_TOKENS × 1024`。若该下限超过 2,621,440 像素，客户端也将 `max_pixels` 设为该值。通用客户端的用量计数取自服务端，缺失字段按零计。

## 运行、位置与回复缓存 {#runs-positions-and-the-reply-cache}

回复缓存只用于续跑崩溃的运行。它从不回答另一次运行或另一个位置的提问，也没有任何途径重放已存回复。

| 项目 | 规则 |
| --- | --- |
| 运行 | `VLMClient(run=...)`，取自命令的 `--run NAME`（默认按日期、时间和进程号新起一个名字，即 `YYYY-MM-DD-HHMMSS-<pid>`，如 `2026-12-02-153012-48213`，因此同一秒启动的两个进程不会共用一次运行）。客户端没有运行名时 `chat` 拒绝发送。`check_api` 不接受 `--run`：其探测请求经 `_request` 发出，不带运行名和种子，也不读写缓存记录（其客户端会打开缓存文件，但不读写任何记录）。 |
| 位置 | 传给 `chat`、`text`、`json` 和 `score_options`：由 JSON 值组成的字典，含 `stage`（这次提问的用途）以及把它与同一阶段其他提问区分开的全部索引。每个调用处显式给出，线程不会改变它。`score_options` 追加 `option_order`；重试的提问带上 `attempt`。 |
| 错误 | `PositionError` 使命令停止：没有运行名、位置缺 `stage` 或不是 JSON、该客户端已问过的位置，或调用方自行传入种子。它不是 `ValueError`，因此处理无效回复的代码不会接住它。 |
| 种子 | `request_seed(run, position)`：将 `[run, position]` 按键排序序列化为 JSON，取 SHA-256 的前 8 个字节，对 2^31 取模，范围 0 至 2,147,483,647，即服务公布的种子范围 [0, 2^31−1]（[OpenAI 兼容 Chat 接口参考](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions)）。除非 31 位取值恰好相撞，不同运行或不同位置的种子不同；续跑时种子不变。 |
| 缓存键 | `request_key`：将 `[model, run, position, body]` 按键排序序列化为 JSON 后计算 SHA-256；提示文字、图片字节、像素限制、采样设置和推理参数都在请求体中。`ResponseCache.put` 保留每个键的首条回复。 |
| 续跑 | 以相同的 `--run` 运行同一命令：已回答的位置取已存回复；其余提问，以及已回答位置上内容有变的请求，都会发送。 |
| 传输失败 | 不写入缓存，续跑时重新发送。 |
| 旧记录 | 引入运行名之前存入的记录（含失败记录）留在文件中，任何键都不会读到它们。 |

| `stage` | 命令 | 其他索引 |
| --- | --- | --- |
| `format_proposal` | `run_task` | task、trial、format、attempt 0–2 |
| `format_reading` | `run_task` | task、format、trial、reading 0–2、attempt 1–2 |
| `reading_rating` | `run_task`，评分一致性消融 | task、format、trial、reading 0–2、question、option_order |
| `baseline_rating` | `run_task` | task、trial、input、question、option_order |
| `variables` | `infer_mental_states` | task、attempt |
| `prior` | `infer_mental_states`；`run_ablations_4_7`（states） | task、variable、repeat 0–2、attempt；`run_ablations_4_7` 中另有 ablation |
| `state_scores` | `infer_mental_states`；`run_ablations_4_7`（states） | task、repeat 0–2、attempt；`run_ablations_4_7` 中另有 ablation |
| `probability_score` | `infer_mental_states`（`state_scores_by_probability`） | task、state、question、option_order |
| `joint_likelihood` | `infer_mental_states`；`run_ablations_4_7`（states、likelihood） | task、likelihood、trial、format、reading、attempt；`run_ablations_4_7` 中为 task、ablation、trial，以及 format 与 reading（states）或 sample 0–14（likelihood），再加 attempt |
| `yes_no_likelihood` | `infer_mental_states`（`yes_no`） | task、likelihood、trial、format、reading、state、option_order |
| `verbal_likelihood` | `infer_mental_states`（`verbal_levels`） | task、likelihood、trial、format、reading、attempt |
| `vlm_posterior` | `run_ablations_4_7`（inference） | task、trial、format、reading、attempt |
| `key_steps` | `run_ablations_0_3` | task、trial、format、reading、attempt |
| `rule_check` | `run_ablations_0_3` | task、trial、request `rules`、attempt；或 task、trial、format、reading、request `answers`、attempt |
| `picture_agreement` | `run_ablations_0_3` | task、trial、format、reading、attempt |
| `whole_reading_match` | `run_ablations_0_3` | task、trial、format、reading、option_order |
| `check_api` | `check_api` | check；思考检查另有 thinking `true` 或 `false` |
| `object_label`、`eating` | `read_scenes baker1` | task、trial、object（从 1 起）或 start 与 end、option_order |
| `path_reading` | `read_scenes baker2` | task、trial、reading 0–4 |
| `object_label`、`arrow_choice` | `read_scenes aboody1` | task、trial、object（仅 `object_label`，从 1 起）、option_order |
| `region_reading` | `read_scenes aboody2` | task、trial、reading 0–4 |
| `pointer`、`colour`、`panel`、`held_box` | `read_scenes wu1`、`wu2` | task、trial；`pointer`：frame 0、index 0–4；`colour`：index、player、option_order；`panel`：frame；`held_box`：frame、box、cell、option_order |

| 索引 | 含义 |
| --- | --- |
| `reading`（`run_task`、`infer_mental_states`、`run_ablations_0_3`） | 该读法在 `run_task` 中自身的序号，0–2，被丢弃的读法也计入。`infer_mental_states` 和 `run_ablations_0_3` 只就有效读法提问，但沿用这一序号；两者保存的失败记录中的 `reading_index`，以及 `infer_mental_states` 的 `dropped_reading` 记录中的 `reading`，都是同一序号。 |
| `attempt` | `format_reading`（与保存的 `selected_attempt` 一致）、`variables`、`prior`、`state_scores`、`joint_likelihood` 和 `vlm_posterior` 从 1 起计；其余阶段从 0 起计。 |
| `likelihood` | 发出请求的组件 6 做法：主似然或某个似然对照。 |
| `repeat`（`prior`、`state_scores`） | 第几次运行，0–2；每次运行各有自己的位置，因而各有自己的种子。 |
| `variable`、`state`、`question` | 变量名；状态在该任务状态列表中的序号，从 0 起计；题目的标签。 |
| `ablation`、`sample`（`run_ablations_4_7`） | `ablation`：该消融的结果行，`original_states` 或 `original_model_vlm_likelihood`。`sample`：真值读法的第几次采样，0–14，同时决定状态的排列顺序。 |
| 输出中的逐读法列表 | `likelihoods.json`（及各似然对照的文件）、检查文件（`ablations_0_3/<check>/checks.json`）和 `ablations_0_3/<ablation>/reading_weights.json` 中，逐读法的列表按有效读法的顺序排列，不注明序号。`representation/format_choice/<format>.json` 将它们对应到 `run_task` 序号：有效读法即其中带记录的读法，按列表顺序排列，读法在该列表中的位置就是其序号。 |

`ordered_map` 在客户端的并发上限内同时处理独立请求，按输入顺序返回结果。

| 用量统计 | 行为 |
| --- | --- |
| 用量统计 | 汇总含续跑时从缓存取得的回复；`live_tokens` 仅统计本客户端收到的回复。`cached_tokens` 是服务端报告的缓存输入（`usage.prompt_tokens_details.cached_tokens`）。`transport_failures` 按原因统计所有尝试均失败的请求。 |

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

传输尝试每次发送相同的请求，不论失败种类如何组合，共 `TRANSPORT_ATTEMPTS`（3）次。需要等待时，第一次失败后等待 1 秒，第二次失败后等待 2 秒。三次都失败时，客户端抛出 `TransportFailure`，其原因逐次写明失败种类，如 `HTTP 500 from the service` 或 `connection dropped (SSLError)`，不含 HTTP 响应详情、密钥、服务地址或主机名。失败不写入缓存，续跑时重新发送；客户端在 `stats.transport_failures` 中按原因计数。`run_task` 和 `infer_mental_states` 的调用方将该项记为缺失并计数，不会作为错误反馈给模型；`read_scenes` 随即停止。

| 命令 | 保存的传输失败 |
| --- | --- |
| `run_task` | 在 `diagnostics.json` 的 `requests` 中保存请求数、不含 `live_tokens` 的 token 总量以及 `transport_failures`。 |
| `infer_mental_states` | 在 `mental_states/diagnostics.json` 的 `requests` 中保存 `transport_failures`，失败记录在 `failures` 中。 |
| `run_ablations_0_3` | 只记在 `ablations_0_3/diagnostics.json` 的失败记录中：传输失败的规则请求、检查请求、图像一致性请求或整份读法匹配问题记为该检查的失败（`no_rules`、`invalid_…`）；关键步骤请求传输失败，只有在其试次因此没有环境时才体现（`no_environment`）。按原因的计数在运行结束时打印。 |
| `read_scenes` | 不保存：遇到第一次传输失败即停止，不写入 `reading/diagnostics.json`。以相同的 `--run` 续跑。 |
