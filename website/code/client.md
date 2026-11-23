# VLM client and configuration

Set `VLM_BASE_URL` to the API base URL of your hosted endpoint or GPU server and `VLM_MODEL` to its served model name. Set `VLM_API_KEY` only for bearer authentication. Shell variables take precedence over the project-root `.env`.

## Requests

`VLMClient.chat` posts the model from `VLMClient.model_id` and the messages to `/chat/completions`. The defaults are `temperature=0`, `seed=0` and `enable_thinking=False`. Thinking calls set `enable_thinking=True` and supply a top-level `thinking_budget`.

| Method | Request and result |
| --- | --- |
| `text` | Places pictures before the prompt, numbers frames in a sequence and returns the answer text. |
| `json` | Requests `response_format={"type":"json_object"}` and parses the answer. The default output limit is 1,024 tokens. |
| `score_options` | Labels 2–20 options with letters and requests one answer token with `logprobs=True` and `top_logprobs=5`. |

For each rotation, the client takes the highest returned probability for each option letter after trimming whitespace. Letters absent from the five alternatives share the remaining probability equally, each capped at the smallest returned probability. The client records the missing option names, normalizes within each rotation, restores the original order and averages. Zero total option weight raises an error.

## Pictures and cached replies

Each picture carries `min_pixels` equal to `VLM_IMAGE_MIN_TOKENS × 1024`. When this minimum exceeds 2,621,440 pixels, the client also sets `max_pixels` to that minimum. General client usage counters use the provider’s counts and default to zero for absent fields.

`request_key` hashes the configured model and complete request body as sorted-key JSON with SHA-256. Changing the prompt, image bytes, pixel limits, seed or thinking controls changes the key. `ResponseCache.put` preserves the first SQLite reply for each key. `ResponseCache.get` reads it on replay.

Identical requests to the same model ID can share a cached reply across endpoints and accounts. Choose separate `VLM_CACHE` paths for independent deployments.

`ordered_map` runs independent calls side by side up to the client's concurrency limit and returns results in input order. Simultaneous identical requests share a reply. Cache-only replay reads sequentially. A missing reply raises MissingCachedRequest.

| Usage accounting | Behavior |
| --- | --- |
| Accounting | Replies retain `usage.prompt_tokens_details.cached_tokens`. The summary includes replayed usage in `cached_tokens` and counts only fresh replies in `live_tokens`. |

[Connection, picture and cache settings](../setup.md)

## Request failures

| Error | Interpretation |
| --- | --- |
| `ConnectionError` | Check connectivity and the configured endpoint. |
| `TimeoutError` | An attempt exceeded `VLM_TIMEOUT_S`. |
| `RuntimeError` on HTTP rejection | HTTP 429 triggers up to three retries after 1, 2 and 4 seconds. Other rejections fail immediately. The error reports the status and response detail with the key redacted. |

Frame preflight collects missing orders before stopping. A default two-design development replay can first regenerate the scoped format run if its summary exists. Direct diagnostics exclude printed live_tokens and separate baseline-client counters. cached_tokens counts server-reported cached input, including replayed usage. For format JSON, timeouts and HTTP 400 containing `Model output became abnormal while generating a JSON response` are stored as validation faults. Even a subsequent live run reads a matching fault before sending. The fault key includes model, content, parameters and image minimum and shares the database across hosts.
