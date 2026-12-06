# VLM client and configuration

Set `VLM_BASE_URL` to the API base URL of your hosted endpoint or GPU server and `VLM_MODEL` to its served model name. Set `VLM_API_KEY` only for bearer authentication. Shell variables take precedence over the project-root `.env`.

## Requests

`VLMClient.chat` posts the model from `VLMClient.model_id` and the messages to `/chat/completions`. Every request carries the sampling settings below, at the top level of the body; a call that sets one of them raises an error before anything is sent. Each request is asked at a position of a run ([runs and the reply cache](#runs-positions-and-the-reply-cache)) and carries the seed the call passes, else `DEFAULT_SEED` (0), as on the main model; repeated samples are asked at positions of their own. `enable_thinking` defaults to the global switch `VLM_THINKING` (off unless set to 1). With thinking on, the call's `thinking_budget` (default `DEFAULT_THINKING_BUDGET`, 16,000, as on the main model) is sent at the top level; with it off no budget is sent. The service's limits, probed on 2026-12-06, are `max_tokens` 131,072 (`MAX_OUTPUT_TOKENS`) and `thinking_budget` 262,144 (`MAX_THINKING_BUDGET`), thinking on or off, and reasoning tokens do not count against `max_tokens`; the client's default `max_tokens` for JSON is that maximum, while thinking budgets stay at the main model's values. `score_options` always sends `enable_thinking=False`: it reads the letters from the first output token. Ablations that think set `enable_thinking=True` themselves.

| Field (`SAMPLING_PARAMETERS`) | Value |
| --- | --- |
| `temperature` | 0.7 |
| `top_p` | 0.8 |
| `top_k` | 20 |
| `min_p` | 0 |
| `presence_penalty` | 1.5 |
| `repetition_penalty` | 1.0 |

The saved notes on the service's API do not document `top_p`, `top_k`, `min_p`, `presence_penalty` or `repetition_penalty`. Whether the service accepts these fields at the top level of the body, and whether they affect the returned log-probabilities, is not confirmed.

| Method | Request and result |
| --- | --- |
| `text` | Takes a text prompt with pictures placed first as numbered frames, or a prompt of text and `Picture` pieces sent in their order, each picture after its label; an animated GIF is sent as every frame, each labelled. Returns the answer text. |
| `json` | Requests `response_format={"type":"json_object"}` and parses the answer. The default output limit is 131,072 tokens (`JSON_OUTPUT_TOKENS`, the service's maximum). |
| `score_options` | Labels 2–20 options with letters and requests one answer token with `logprobs=True` and `top_logprobs=5`. Every option question in the project is asked in `OPTION_ROTATIONS` (2) cyclic orders of its options, averaged. |

For each rotation, the client takes the highest returned probability for each option letter after trimming whitespace. Letters absent from the five alternatives share the remaining probability equally, each capped at the smallest returned probability, and the result is marked not covered with the missing option names. The client normalizes within each rotation, restores the original order and averages. Zero total option weight raises an error. The service returns at most five alternatives, so an answer with more than five options is never covered. Answers to participant questions that are not covered are missing and counted, never filled; the fixed scene readers use the shared estimate (the `baker1` object crops have seven labels). With `bound_missing=True`, used by the key-step questions, each missing letter instead takes the smallest returned probability (the fifth best), its upper bound. The service documentation does not say whether the returned log-probabilities are taken before or after temperature, `top_p` and `top_k`.

## Pictures

Each picture carries `min_pixels` equal to `VLM_IMAGE_MIN_TOKENS × 1024`. When this minimum exceeds 2,621,440 pixels, the client also sets `max_pixels` to that minimum. General client usage counters use the provider’s counts and default to zero for absent fields.

## Runs, positions and the reply cache

The reply cache only resumes a crashed run. It never answers another run or another position, and nothing replays stored replies.

| Item | Rule |
| --- | --- |
| Run | `VLMClient(run=...)`, from the command's `--run NAME` (default: a new name from the date, time and process id, `YYYY-MM-DD-HHMMSS-<pid>`, such as `2026-12-02-153012-48213`, so two processes started in the same second never share a run). `chat` refuses a client without a run. `check_api` takes no `--run`: its probe goes through `_request` with no run, seed or cache rows (its client opens the cache file but reads or writes no rows). |
| Position | Passed to `chat`, `text`, `json` and `score_options`: a dict of JSON values with `stage`, the purpose of the ask, and every index that tells it from the stage's other asks. Each call site sets it; threads do not change it. `score_options` adds `option_order`; a retried ask carries its `attempt`. |
| Errors | `PositionError` stops the command: no run, a position without `stage` or not JSON, or a position this client already asked. It is not a `ValueError`, so no handler of invalid replies takes it. |
| Seed | `DEFAULT_SEED` (0) unless the call passes its own, as on the main model: `format_reading` reading r with seed r (each attempt); `prior` and `state_scores` repeat k with seed k (each attempt); in `run_ablations_4_7` the `joint_likelihood` sample s with seed s; `path_reading`, `region_reading` and `pointer` reading or index k with seed k. A resumed run sends the same seed. |
| Cache key | `request_key`: SHA-256 of `[model, run, position, body]` as sorted-key JSON; the prompt, image bytes, pixel limits, sampling settings and thinking controls are in the body. `ResponseCache.put` keeps the first reply per key. |
| Resume | The same command with the same `--run`: an answered position takes its stored reply; every other ask, and a changed request at an answered position, is sent. |
| Transport failure | Nothing is stored, so a resumed run sends the request again. |
| Older rows | Rows stored before runs were named, failure rows included, stay in the file; no key reaches them. |

| `stage` | Command | Other indices |
| --- | --- | --- |
| `format_proposal` | `run_task` | task, trial, format, attempt 0–2 |
| `format_reading` | `run_task` | task, format, trial, reading 0–2, attempt 1–2 |
| `reading_rating` | `run_task`, rating-agreement ablation | task, format, trial, reading 0–2, question, option_order |
| `baseline_rating` | `run_task` | task, trial, input, question, option_order |
| `variables` | `infer_mental_states` | task, attempt |
| `prior` | `infer_mental_states`; `run_ablations_4_7` (states) | task, variable, repeat 0–2, attempt; in `run_ablations_4_7` also ablation |
| `state_scores` | `infer_mental_states`; `run_ablations_4_7` (states) | task, repeat 0–2, attempt; in `run_ablations_4_7` also ablation |
| `probability_score` | `infer_mental_states` (`state_scores_by_probability`) | task, state, question, option_order |
| `joint_likelihood` | `infer_mental_states`; `run_ablations_4_7` (states, likelihood) | task, likelihood, trial, format, reading, attempt; in `run_ablations_4_7` task, ablation, trial, format and reading (states) or sample 0–14 (likelihood), attempt |
| `yes_no_likelihood` | `infer_mental_states` (`yes_no`) | task, likelihood, trial, format, reading, state, option_order |
| `verbal_likelihood` | `infer_mental_states` (`verbal_levels`) | task, likelihood, trial, format, reading, attempt |
| `vlm_posterior` | `run_ablations_4_7` (inference) | task, trial, format, reading, attempt |
| `key_steps` | `run_ablations_0_3` | task, trial, format, reading, attempt |
| `rule_check` | `run_ablations_0_3` | task, trial, request `rules`, attempt; or task, trial, format, reading, request `answers`, attempt |
| `picture_agreement` | `run_ablations_0_3` | task, trial, format, reading, attempt |
| `whole_reading_match` | `run_ablations_0_3` | task, trial, format, reading, option_order |
| `check_api` | `check_api` | check, and for the thinking check thinking `true` or `false` |
| `object_label`, `eating` | `read_scenes baker1` | task, trial, object (from 1) or start and end, option_order |
| `path_reading` | `read_scenes baker2` | task, trial, reading 0–4 |
| `object_label`, `arrow_choice` | `read_scenes aboody1` | task, trial, object (`object_label` only, from 1), option_order |
| `region_reading` | `read_scenes aboody2` | task, trial, reading 0–4 |
| `pointer`, `colour`, `panel`, `held_box` | `read_scenes wu1`, `wu2` | task, trial; `pointer`: frame 0, index 0–4; `colour`: index, player, option_order; `panel`: frame; `held_box`: frame, box, cell, option_order |

| Index | Meaning |
| --- | --- |
| `reading` (`run_task`, `infer_mental_states`, `run_ablations_0_3`) | The reading's own index in `run_task`, 0–2, dropped readings counted. `infer_mental_states` and `run_ablations_0_3` ask only about valid readings and keep that index; both save the same index as `reading_index` in failure records, and `infer_mental_states` also as `reading` in `dropped_reading` records. |
| `attempt` | From 1 in `format_reading` (as the saved `selected_attempt`), `variables`, `prior`, `state_scores`, `joint_likelihood` and `vlm_posterior`; from 0 in every other stage. |
| `likelihood` | The component 6 method that asked: the main likelihood or a likelihood control. |
| `repeat` (`prior`, `state_scores`) | The run, 0–2; each run is its own position and is sent with seed k for repeat k. |
| `variable`, `state`, `question` | The variable's name; the state's place in the task's list of states, from 0; the question's tag. |
| `ablation`, `sample` (`run_ablations_4_7`) | `ablation`: the ablation's row, `original_states` or `original_model_vlm_likelihood`. `sample`: the truth reading's sample, 0–14, which also shuffles the order of the states. |
| Per-reading lists in the outputs | In `likelihoods.json` (and each likelihood control's file), the check files (`ablations_0_3/<check>/checks.json`) and `ablations_0_3/<ablation>/reading_weights.json`, the lists per reading follow valid-reading order and name no index. `representation/format_choice/<format>.json` maps them to the `run_task` index: the valid readings are its readings with a record, in list order, and a reading's place in that list is its index. |

`ordered_map` runs independent calls side by side up to the client's concurrency limit and returns results in input order.

| Usage accounting | Behavior |
| --- | --- |
| Accounting | Totals include replies taken from the cache on resume; `live_tokens` counts only replies this client received. `cached_tokens` is the service-reported cached input (`usage.prompt_tokens_details.cached_tokens`). `transport_failures` counts the requests that failed every attempt, by reason. |

[Connection, picture and cache settings](../setup.md)

## Request failures

| Error | Handling |
| --- | --- |
| Timeout after `VLM_TIMEOUT_S` | Transport attempt, sent again at once |
| HTTP 400 with `Model output became abnormal while generating a JSON response` (the service aborted JSON generation) | Transport attempt, sent again at once |
| HTTP 500, 502, 503 or 504 | Transport attempt, sent again after a wait |
| Connection dropped while sending or reading, an error body included: `ssl.SSLError` except a failed certificate check, `ConnectionResetError`, `BrokenPipeError`, `http.client.RemoteDisconnected` or `http.client.IncompleteRead`, raised directly or as a `URLError` reason | Transport attempt, sent again after a wait |
| HTTP 429 | Up to three retries after 1, 2 and 4 seconds, then `RuntimeError`: the command stops |
| Any other HTTP status | `RuntimeError` with the status and the response detail, key redacted: the command stops |
| Any other `URLError` reason (connection refused, name resolution, a failed certificate check) | `ConnectionError` "VLM server not reachable": the command stops. Check connectivity and the configured endpoint. |
| Any other network error raised directly, such as `ConnectionAbortedError` or `http.client.BadStatusLine` | Raised with its own type: the command stops |

Transport attempts send the same request, `TRANSPORT_ATTEMPTS` (3) in all, whatever their mix. A wait is 1 second after the first failed attempt and 2 seconds after the second. When all three fail, the client raises `TransportFailure`, whose reason names each failure, such as `HTTP 500 from the service` or `connection dropped (SSLError)`, and holds no HTTP detail, key, service URL or host. Nothing is stored, so a resumed run sends the request again; the client counts the failure by reason in `stats.transport_failures`. In `run_task` and `infer_mental_states` the caller counts the item as missing and never shows the failure to the model as a fault; `read_scenes` stops.

| Command | Transport failures saved |
| --- | --- |
| `run_task` | The request count, the token totals without `live_tokens` and `transport_failures`, under `requests` in `diagnostics.json`. |
| `infer_mental_states` | `transport_failures` under `requests` in `mental_states/diagnostics.json`, beside the failure records under `failures`. |
| `run_ablations_0_3` | None apart from the failure records in `ablations_0_3/diagnostics.json`: a rules, check or picture-agreement request or a whole-reading question that failed in transport is that check's failure (`no_rules`, `invalid_…`); a failed key-step request shows only when its trial is left without an environment (`no_environment`). The counts by reason are printed at the end. |
| `read_scenes` | None: it stops at the first transport failure and does not write `reading/diagnostics.json`. Resume it with the same `--run`. |
