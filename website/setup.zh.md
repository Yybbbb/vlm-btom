# 环境配置

## 安装与数据来源

安装 Python 3.11 或更高版本及 uv（例如在虚拟环境中运行 `python -m pip install uv`），在项目根目录运行 `uv sync`。Wu 还需 Node.js 及 Pillow 可找到的 Arial.ttf 字体以核对画面。Baker 转换程序用 SciPy 读取 MATLAB 数组。

| 在 `data/external/` 下的位置 | 材料及发布来源 |
| --- | --- |
| `counterfactual_agents/` | 克隆作者发布的网格、实验脚本、动画帧、被试评分。 [Wu et al.](https://github.com/cicl-stanford/counterfactual_agents) |
| `coggym/EML/Aboody2025Inferring/` | 将 CogGym 克隆至 `coggym/`，保留试次定义、图片和个体回答。 [CogGym](https://github.com/lance-ying/coggym)；指令材料遵循其[提示构建程序](https://github.com/lance-ying/coggym/blob/c88401de8822bf27fbaff7246718b10ccfc702b7/evaluation/prompt_builder.py)（提交 c88401d）的规则，规则复制到 `vlmbtom.tasks.instruction_rule`。 |
| `aboody_osf/Data/` | 解压作者在 OSF 发布的被试数据和刺激材料 CSV 表。 [Aboody et al.](https://osf.io/pjy6x/) |
| `BToM/` | 克隆 Baker 数据仓库，保留 `BeliefDesireInference/`（校园脚本、图像及 MATLAB 数组）和 `WhatisWhere/`（餐厅路径及评分）。 [BToM](https://github.com/clbaker/BToM) |

在支持 SIGALRM 的 POSIX 系统上运行。Wu 指令提取需要 PATH 中的 Node。将 Arial.ttf 安装至 Pillow 可搜索的字体目录，并验证文件名 `uv run --no-sync python -c "from PIL import ImageFont; ImageFont.truetype('Arial.ttf', 20)"`.

| 数据集 | 相对来源目录的文件 | 实验期间保留 |
| --- | --- | --- |
| Wu (`N=1,2`) | `model/grids/experimentN/<number>.txt`, `model/experiments/experimentN/experimentN.json`, `data/experimentN/intention/trials.csv`. `docs/experimentN/intention/`: `instructions/text.js`, `js/{utils,infer-intention}.js`, `js/trial_info.js` (N=2), `trials/<number>/[0-9][0-9].png` | 全部。Wu 直接读取，Wu 2 也读取 Wu 1 的措辞。 |
| CogGym | `exp{1,2}/{trial.jsonl,instruction.jsonl,human_data_ind.json}` + media_url | 引用的媒体，包括 `exp2/assets/{exp2-013,exp2-025}.png`。`exp1/assets/exp1-013.jpg` 是 `exp1-007.jpg` 的副本，只在转换时读取。 |
| OSF Data | `Experiment 1 Data_Participants.csv`, `Experiment 2 Data_Participants.csv`, `Experiment 1 Data_Main Model.csv`, `Experiment 2 Data_Model.csv` | 仅转换时使用，后两表提供刺激属性。 |
| BToM/BeliefDesireInference | `code/{expt_familiarization,expt_familiarization_scenario,expt_bel_des_inf1,names}.m`, `correlation_analysis.m`, `data/{stimuli,human_data}.mat`, `data/rawdata/*.mat`, `data/img/{agent1,agent1_eat,truck_k,truck_l,truck_m}.png` | `data/img/` |
| BToM/WhatisWhere | `run_btom_train.m`, `run_btom.m`, `run_motionheuristic.R`, `bscv_analysis.m`, `Data/carts.csv` | 仅转换时使用 |

Aboody 转换程序使用 CogGym 与 OSF，在 `outputs/tasks/<task>/` 下为两个任务生成 data.json 和 validation.json。Baker 程序先转换校园、再转换餐厅，生成 data.json、刺激图、问题图、熟悉阶段图片，以及 `baker1/checks/visibility.json`，即在每一帧上将绘图程序的可见性判断与独立计算核对的结果。餐厅转换失败时校园文件可能已写入。

在项目根目录的 `.env` 或环境变量中设置以下连接参数，环境变量优先。用 `uv run --no-sync python -m vlmbtom.commands.check_api` 检查连接。

## 环境变量

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `VLM_BASE_URL` | 必填 | 托管 API 或自建 GPU 服务器的基础地址，客户端追加 `/chat/completions` |
| `VLM_MODEL` | 必填 | 请求中的模型名，须可用作单个目录名 |
| `VLM_API_KEY` | 空 | Bearer 认证密钥；留空即省略认证头 |
| `VLM_CACHE` | `.cache/vlm_replies.sqlite` | 回复数据库，支持绝对路径，相对路径以项目根目录为基准 |
| `VLM_TIMEOUT_S` | `900` | 每次 HTTP 尝试的超时秒数 |
| `VLM_CONCURRENCY` | `8` | 每个客户端的并发请求上限（至少 1） |
| `VLM_IMAGE_MIN_TOKENS` | `1024` | 每张图的最低 token 数（64 至 16,384） |
| `VLM_THINKING` | `0` | 全局思考开关，`0` 或 `1`。凡是自己没有设置 `enable_thinking` 的请求都跟随它（读选项概率的请求始终不开；开思考的消融自行设置）。设为 `1` 时结果写入 `outputs/models/<model>-thinking/`。 |
| `WU_REPO` | `data/external/counterfactual_agents` | Wu 数据仓库目录 |
| `FORMAT_CHOICE_PROMPT_TOKEN_LIMIT` | 未设置 | 格式选择客户端新请求的累计输入 token 上限 |
| `FORMAT_CHOICE_COMPLETION_TOKEN_LIMIT` | 未设置 | 独立的累计输出 token 上限。用量返回前，每个请求预留其 `max_tokens`，思考开启时再加思考预算（提案和读图为 131,072 + 262,144），因为思考不计入 `max_tokens`；上限低于单个请求的预留时，任何请求都不会发出 |
| `FORMAT_CHOICE_USAGE_LOG` | 缓存旁，按接口与模型区分 | 设置任一上限后记录服务端报告的用量。同一账本一次供一个运行中的预算客户端使用。显式路径指定各次运行共用的账本。 |

两项上限均未设置时不限制用量，也不读写账本。回复数据库只用于续跑崩溃的运行：已存回复只回答模型名、运行名、位置和请求都相同的提问（见[运行与回复缓存](code/client.zh.md#runs-positions-and-the-reply-cache)）。

目录可在启动前通过环境变量指定：`VLM_PROJECT_ROOT` 默认为代码仓库，`VLM_SOURCE_ROOT` 默认为 `data/external`，`VLM_OUTPUT_ROOT` 默认为 `outputs`。相对数据及输出路径以项目根目录为基准。

## 接口要求

| 操作 | 请求与预期响应 |
| --- | --- |
| 传输 | 向 `VLM_BASE_URL/chat/completions` POST 含 `model` 和 `messages` 的 JSON。密钥为空时省略 Authorization 请求头。 |
| 文本与图片 | 支持系统文本及用户内容数组，其中可含文本和一张或多张图片。`image_url.url` 为 base64 数据 URL（PNG、JPEG、GIF、WebP）。回答文本位于 `choices[0].message.content`。 |
| 图片尺寸（扩展） | 每个图片项携带 `min_pixels = VLM_IMAGE_MIN_TOKENS × 1024`。该下限超过 2,621,440 像素时同时发送相同值的 `max_pixels`。 |
| 采样 | 每个请求在顶层接受 `temperature` 0.7、`top_p` 0.8、`top_k` 20、`min_p` 0、`presence_penalty` 1.5 和 `repetition_penalty` 1.0，以及整数 `seed` 和 `max_tokens`。每个请求的种子由运行名和位置得出，取值 0 至 2^31 − 1，即服务公布的种子范围（见 [VLM 客户端](code/client.zh.md#runs-positions-and-the-reply-cache)）。已保存的服务 API 笔记没有记载 `top_p`、`top_k`、`min_p`、`presence_penalty` 和 `repetition_penalty`；服务是否接受请求体顶层的这些字段，以及它们是否影响返回的对数概率，均未确认（见 [VLM 客户端](code/client.zh.md)）。 |
| 思考（扩展） | 每次请求均带顶层 `enable_thinking`（默认 false），有思考预算时还带 `thinking_budget`。 |
| JSON | 接受 `response_format={"type":"json_object"}`，在回答文本中返回可解析的 JSON。 |
| 选项评分 | 接受 `max_tokens=1`、`logprobs=true`、`top_logprobs=5`。`choices[0].logprobs.content[0].top_logprobs` 须返回非空列表，每项含 `token` 和 `logprob`。缺失的选项字母会被记录。 |

启用 token 上限时需要数值型 `usage.prompt_tokens` 和 `usage.completion_tokens`。服务模型名也是输出目录名，必须是单个非空路径分量，排除 `.` 和 `..`。连接检查通过表示一次带采样设置、输出上限为八个 token 的请求返回非空文本；图片、JSON、对数概率、用量、目录名及思考和像素设置仍需分别验证。
