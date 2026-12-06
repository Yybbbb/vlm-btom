# Setup

## Installation and source data

Install Python 3.11 or later and uv (for example, `python -m pip install uv` in a virtual environment). From the project root, run `uv sync`. Wu additionally requires Node.js and a Pillow-discoverable Arial.ttf for the display checks. The Baker converter uses SciPy to read MATLAB arrays.

| Place under `data/external/` | Material and publisher |
| --- | --- |
| `counterfactual_agents/` | Clone the authors’ grids, experiment scripts, animation frames and participant responses. [Wu et al.](https://github.com/cicl-stanford/counterfactual_agents) |
| `coggym/EML/Aboody2025Inferring/` | Clone CogGym into `coggym/` for the trial definitions, pictures and individual responses. [CogGym](https://github.com/lance-ying/coggym); instruction material follows the rule of its [prompt builder](https://github.com/lance-ying/coggym/blob/c88401de8822bf27fbaff7246718b10ccfc702b7/evaluation/prompt_builder.py) (commit c88401d), copied into `vlmbtom.tasks.instruction_rule`. |
| `aboody_osf/Data/` | Extract the participant and stimulus CSV tables from the authors’ OSF release. [Aboody et al.](https://osf.io/pjy6x/) |
| `BToM/` | Clone the Baker release with `BeliefDesireInference/` (campus scripts, sprites and MATLAB arrays) and `WhatisWhere/` (hall paths and ratings). [BToM](https://github.com/clbaker/BToM) |

Use a POSIX system with SIGALRM. Install Node on PATH for Wu instruction extraction. Install Arial.ttf in a Pillow font search directory and verify its filename with `uv run --no-sync python -c "from PIL import ImageFont; ImageFont.truetype('Arial.ttf', 20)"`.

| Dataset | Files relative to the source directory | Keep for experiments |
| --- | --- | --- |
| Wu (`N=1,2`) | `model/grids/experimentN/<number>.txt`, `model/experiments/experimentN/experimentN.json`, `data/experimentN/intention/trials.csv`. `docs/experimentN/intention/`: `instructions/text.js`, `js/{utils,infer-intention}.js`, `js/trial_info.js` (N=2), `trials/<number>/[0-9][0-9].png` | All. Wu loads directly. Wu 2 also reads Wu 1 wording. |
| CogGym | `exp{1,2}/{trial.jsonl,instruction.jsonl,human_data_ind.json}` + media_url | Referenced media, including `exp2/assets/{exp2-013,exp2-025}.png`. `exp1/assets/exp1-013.jpg`, a copy of `exp1-007.jpg`, is read only for conversion. |
| OSF Data | `Experiment 1 Data_Participants.csv`, `Experiment 2 Data_Participants.csv`, `Experiment 1 Data_Main Model.csv`, `Experiment 2 Data_Model.csv` | Conversion only. The last two supply stimulus facts. |
| BToM/BeliefDesireInference | `code/{expt_familiarization,expt_familiarization_scenario,expt_bel_des_inf1,names}.m`, `correlation_analysis.m`, `data/{stimuli,human_data}.mat`, `data/rawdata/*.mat`, `data/img/{agent1,agent1_eat,truck_k,truck_l,truck_m}.png` | `data/img/` |
| BToM/WhatisWhere | `run_btom_train.m`, `run_btom.m`, `run_motionheuristic.R`, `bscv_analysis.m`, `Data/carts.csv` | Conversion only |

The Aboody builder uses CogGym and OSF to write both tasks’ data.json and validation.json under `outputs/tasks/<task>/`. The Baker builder uses the two BToM folders, writes campus first and food hall second, and produces data.json, stimulus, question and familiarization pictures, and `baker1/checks/visibility.json`, the drawer's visibility test checked against an independent computation on every frame. Campus files can already exist if hall conversion fails.

Set the connection variables below in the project-root `.env` or shell. Shell values take precedence. Check the endpoint with `uv run --no-sync python -m vlmbtom.commands.check_api`.

## Settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `VLM_BASE_URL` | Required | API base URL of your hosted endpoint or GPU server. The client appends `/chat/completions`. |
| `VLM_MODEL` | Required | Served model name sent in requests. Use a single directory name for model outputs. |
| `VLM_API_KEY` | Empty | Optional bearer credential. Leave empty to omit the Authorization header. |
| `VLM_CACHE` | `.cache/vlm_replies.sqlite` | SQLite reply database, relative to project root unless absolute |
| `VLM_TIMEOUT_S` | `900` | Seconds per HTTP attempt |
| `VLM_CONCURRENCY` | `8` | Concurrent requests per client (at least 1) |
| `VLM_IMAGE_MIN_TOKENS` | `1024` | Image minimum in tokens (64–16,384) |
| `VLM_THINKING` | `0` | Global thinking switch, `0` or `1`. Sets `enable_thinking` on every request that does not set it itself (option-probability questions always have it off; ablations that think say so themselves). Runs with `1` write to `outputs/models/<model>-thinking/`. |
| `WU_REPO` | `data/external/counterfactual_agents` | Wu dataset checkout |
| `FORMAT_CHOICE_PROMPT_TOKEN_LIMIT` | Unset | Cumulative prompt-token cap for new format-choice client requests |
| `FORMAT_CHOICE_COMPLETION_TOKEN_LIMIT` | Unset | Independent cumulative completion-token cap. Until its usage is known, each request reserves its `max_tokens` plus, with thinking on, its thinking budget (131,072 + 262,144 for proposals and readings), since thinking does not count against `max_tokens`; a cap below one request's reservation admits no request |
| `FORMAT_CHOICE_USAGE_LOG` | Beside the cache, per endpoint and model | Ledger of reported usage when either limit is set. Use one active budget client per ledger. An explicit path selects the ledger shared by runs. |

With both limits unset, usage is uncapped and the client opens no ledger. The reply database only resumes a crashed run: a stored reply answers only the same model, run name, position and request ([runs and the reply cache](code/client.md#runs-positions-and-the-reply-cache)).

Shell path overrides are `VLM_PROJECT_ROOT` (default checkout), `VLM_SOURCE_ROOT` (default `data/external`) and `VLM_OUTPUT_ROOT` (default `outputs`). Relative source and output paths resolve against the project root.

## Endpoint requirements

| Operation | Request and expected reply |
| --- | --- |
| Transport | POST JSON to `VLM_BASE_URL/chat/completions` with `model` and `messages`. An empty key omits the Authorization header. |
| Text and images | Accept system text and user content arrays with text and one or more base64 data URLs in `image_url.url` (PNG, JPEG, GIF, WebP). Return text in `choices[0].message.content`. |
| Image sizing (extension) | Each image part carries `min_pixels = VLM_IMAGE_MIN_TOKENS × 1024`. When this minimum exceeds 2,621,440 pixels, the client sends the same value as `max_pixels`. |
| Sampling | Accept `temperature` 0.7, `top_p` 0.8, `top_k` 20, `min_p` 0, `presence_penalty` 1.5 and `repetition_penalty` 1.0 at the top level of every request, an integer `seed` and `max_tokens`. Each request's seed comes from its run name and position, from 0 to 2^31 − 1, the service's published seed range ([VLM client](code/client.md#runs-positions-and-the-reply-cache)). The saved notes on the service's API do not document `top_p`, `top_k`, `min_p`, `presence_penalty` or `repetition_penalty`; whether the service accepts them at the top level, and whether they affect the returned log-probabilities, is not confirmed ([VLM client](code/client.md)). |
| Thinking (extensions) | Accept top-level `enable_thinking` on every call (default false) and `thinking_budget` on budgeted calls. |
| JSON | Accept `response_format={"type":"json_object"}` and return parseable JSON in the assistant text. |
| Option scoring | Accept `max_tokens=1`, `logprobs=true`, `top_logprobs=5`. Return a nonempty list of `token` and `logprob` pairs in `choices[0].logprobs.content[0].top_logprobs`. Missing option letters are recorded. |

With a token cap the format client requires numeric `usage.prompt_tokens` and `usage.completion_tokens`. The served ID doubles as the output folder name and must be one nonempty path component other than `.` or `..`. A passing probe received nonempty text in one eight-token request carrying the sampling settings. Images, JSON, logprobs, usage, folder validity and compliance with thinking and pixel limits require separate checks.
