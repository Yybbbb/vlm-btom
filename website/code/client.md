# VLM client and configuration

Set `VLM_BASE_URL` to the API base URL of your hosted endpoint or GPU server and `VLM_MODEL` to its served model name. Set `VLM_API_KEY` only for bearer authentication. Shell variables take precedence over the project-root `.env`.

## Requests

`VLMClient.chat` posts the model from `VLMClient.model_id` and the messages to `/chat/completions`. Every request carries the sampling settings below, at the top level of the body; a call that sets one of them raises an error before anything is sent. The other defaults are `seed=0` and `enable_thinking=False`; repeated samples pass their own seed. Thinking calls set `enable_thinking=True` and supply a top-level `thinking_budget`.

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
| `json` | Requests `response_format={"type":"json_object"}` and parses the answer. The default output limit is 1,024 tokens. |
| `score_options` | Labels 2–20 options with letters and requests one answer token with `logprobs=True` and `top_logprobs=5`. Every option question in the project is asked in `OPTION_ROTATIONS` (2) cyclic orders of its options, averaged. |

For each rotation, the client takes the highest returned probability for each option letter after trimming whitespace. Letters absent from the five alternatives share the remaining probability equally, each capped at the smallest returned probability, and the result is marked not covered with the missing option names. The client normalizes within each rotation, restores the original order and averages. Zero total option weight raises an error. The service returns at most five alternatives, so an answer with more than five options is never covered. Answers to participant questions that are not covered are missing and counted, never filled; the fixed scene readers use the shared estimate (the `baker1` object crops have seven labels). With `bound_missing=True`, used by the key-step questions, each missing letter instead takes the smallest returned probability (the fifth best), its upper bound. The service documentation does not say whether the returned log-probabilities are taken before or after temperature, `top_p` and `top_k`.

## Pictures and cached replies

Each picture carries `min_pixels` equal to `VLM_IMAGE_MIN_TOKENS × 1024`. When this minimum exceeds 2,621,440 pixels, the client also sets `max_pixels` to that minimum. General client usage counters use the provider’s counts and default to zero for absent fields.

`request_key` hashes the configured model and complete request body as sorted-key JSON with SHA-256. Changing the prompt, image bytes, pixel limits, sampling settings, seed or thinking controls changes the key. `ResponseCache.put` preserves the first SQLite reply for each key. `ResponseCache.get` reads it on replay.

Identical requests to the same model ID can share a cached reply across endpoints and accounts. Choose separate `VLM_CACHE` paths for independent deployments.

`ordered_map` runs independent calls side by side up to the client's concurrency limit and returns results in input order. Simultaneous identical requests share a reply. Cache-only replay reads sequentially. A missing reply raises MissingCachedRequest.

| Usage accounting | Behavior |
| --- | --- |
| Accounting | Replies retain `usage.prompt_tokens_details.cached_tokens`. The summary includes replayed usage in `cached_tokens` and counts only fresh replies in `live_tokens`. |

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

Transport attempts send the same request, `TRANSPORT_ATTEMPTS` (3) in all, whatever their mix. A wait is 1 second after the first failed attempt and 2 seconds after the second. When all three fail, the client raises `TransportFailure`, whose reason names each failure, such as `HTTP 500 from the service` or `connection dropped (SSLError)`, and holds no HTTP detail, key, service URL or host. The cache records the failure, so a cache-only replay raises it again. The caller counts the item as missing and never shows the failure to the model as a fault.

Frame preflight collects missing orders before stopping. Direct diagnostics exclude printed live_tokens and separate baseline-client counters. cached_tokens counts server-reported cached input, including replayed usage. A live run sends a request with a recorded transport failure again; a reply it receives then takes precedence on replay.
