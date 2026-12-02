# Predictive check (component 3)

Ablations `structured_predictive_check_per_step` and `structured_predictive_check_rolled_forward` ([reading weights](reading-weights.md#weights)). Analysis by synthesis: from a reading's state and its agents' moves, the VLM predicts, in the reading's own format, what later pictures show; each predicted value is then judged against the real picture. Both run in `infer_mental_states` after the likelihood requests and after the other checks that are on (per step first). Answers are stated "yes" or "no" after thinking.

The egg hunt and pirates (`aboody1`, `aboody2`) have one picture per trial, so the check does not apply: requesting it there stops the run before any request with `ValueError: The predictive check (<ablations>) does not apply to <task>: it needs trials of several pictures`.

## Entries {#entries}

Per picture: an entry recorded per picture or, in a trial of several pictures, a collection with one item per picture, as the [environment and the situation before a step](bayesian-inference.md#per-trial) count it (`situation.is_series`). This depends on the reading's values, so the groups, the reply template, the reply check and "nothing to predict" are per reading. A layout collection that happens to have one item per picture counts too, so it is predicted and judged per picture (e.g. `baker1` `building_corners`, four corners, in trials of 4 pictures; `parking_spots` in trials of 2).

| Group | Entries of the reading | In the prediction request |
| --- | --- | --- |
| Moves | Every entry with an actor. The format prompt asks for an actor only on an agent's observed action, but validation accepts any listed object, so some formats give one to a box, star or wall (`boxA_pos [action of box_a]`); such an entry is a move here too. All of them are given, since an agent's move cannot be predicted from physics. | Per picture with one item per picture: the items at the pictures of the move (per step t and t + 1; rolled forward every picture). Any other: whole. Each marked `[action of <actor>]`. |
| Predicted | Every entry without an actor that is per picture | Its value at the start picture only (the state), undetermined unless the value has one item per picture. Predicted at the asked pictures. |
| Other | Every other entry without an actor (layout, constants, a collection without one item per picture) | Whole, with the state |

A reading with no predicted entry, or of a format with no entry with an actor, gets no request: it gets no result and a failure.

!!! warning "Later pictures in the prediction request"
    The prediction request never shows a predicted entry's value at a predicted picture. It can still carry later pictures, by design:

    - an entry that is not per picture is shown whole, even when it is where an agent ended up or a path;
    - per step, so is an agent's entry without one item per picture, such as one move per step between pictures (one item fewer than pictures), later moves included (314 of the 1,335 checkable saved readings of several pictures before 2026-12-01);
    - an entry whose actor is not an agent is a move all the same, so its values at the predicted pictures are shown, not predicted (per step at t and t + 1, rolled forward at every picture; `boxA_pos [action of box_a]`). Of those checkable saved readings, `wu1` 103 of 571, `wu2` 27 of 329 and `baker1` 8 of 435 have an entry whose actor is an object such as a box, star or wall;
    - the definitions and recognition cues, which the format's author wrote after seeing every picture, can describe later pictures (`box_movable`: "at one point gains a blue outline"; a timer defined as "10,9,8,7,6,5,4,3,2,1,0,0").

## Modes {#modes}

| Mode | Prediction request | Comparison request | v and n |
| --- | --- | --- | --- |
| Per step, `structured_predictive_check_per_step` | One per step t → t + 1: the state at t and the moves at t and t + 1; predicts picture t + 1 | One per step with a claim: picture t + 1 alone, labelled Frame t + 1 and captioned "The picture labelled Frame t + 1 is frame t + 1 of one animation, with frames numbered from 0."; that step's claims | Summed over the steps. One failed step leaves the reading without a result; the other steps' answers are kept. |
| Rolled forward, `structured_predictive_check_rolled_forward` | One per reading: the state at picture 0 and the moves at every picture; predicts pictures 1 to the last. The predictor sees no reading state after picture 0, so an early wrong move of the reading makes every later predicted picture wrong. | One per reading with a claim: every picture exactly as [picture agreement](picture-agreement.md) sends them (every frame, and the question picture in `baker1`), every claim | From the one comparison |

## Requests {#requests}

| Request | Input, in order | Asked for | Valid reply |
| --- | --- | --- | --- |
| Prediction (thinking, text only) | Instruction text (pictures not shown); "A written description of one animation, with pictures numbered from 0 to T − 1, uses these definitions:", then the objects with their recognition cues, the coordinate frame with its description, and every entry's name, kind, definition and own coordinate convention; the state at the start picture; the agents' entries; the request | The value of each predicted entry at the asked picture(s), from the state, the agents' entries and the task's rules in the instructions, as its definition and the frame give it; null for a value they leave undetermined. `{"predictions":{"<entry>":[…]}}`, given as a template with one placeholder per asked picture (an enum's placeholder lists its choices) | Exactly the reading's predicted entries, each a list with one item per asked picture; each item null or passing the reading's own value checks (`comparison.item_fault`: item kind, enum choice, inside the frame's extent, whole-number cell or pixel index) |
| Comparison (thinking) | [Picture agreement](picture-agreement.md)'s request: instruction text (pictures not shown); the picture(s) checked with their caption; "Picture t means the picture labelled Frame t"; the objects with their cues, the frame, the claimed entries' definitions; the numbered claims | For each claim, "yes" if the pictures show it and "no" if not. `{"answers":["..."]}` | One answer per claim, in order, exactly `yes` or `no` |

| Claims | Detail |
| --- | --- |
| Text | `In picture t, <entry> is <value>.`, one per determined predicted value, value as JSON (picture agreement's claim code for an entry recorded per picture; a predicted collection is claimed per picture too). A null gives no claim. |
| No claim | A step, or a rolled-forward prediction, without a determined value needs no comparison: v = n = 0 for it. |
| What the judge sees | Not the reading's own values. As in picture agreement, the claims are introduced as coming from a written description of the pictures; the judge is not told they are predictions. |

## Settings {#settings}

| Setting | Value |
| --- | --- |
| Prediction | Thinking budget 8,000 (`PREDICTION_THINKING_BUDGET`); reply room `max_tokens` 12,000 (`PREDICTION_REPLY_TOKENS`), the format proposal's output limit (`PROPOSAL_OUTPUT_TOKENS`). Reading requests send max(3,000, 512 + 16 × slots) with no cap, more than 12,000 above 718 slots. On this service `max_tokens` bounds the reply after thinking ([requests](reading-weights.md#requests)). |
| Largest prediction reply | Rolled forward. Saved readings before 2026-12-01, stretched to the current frames: at most 3,324 JSON characters, about 1,830 tokens (`baker1`, 10 predicted entries × 30 pictures). The checkable saved reading with the most predicted entries (12, a `wu1` `everything` reading) on the longest trial (32 predicted pictures), items of the saved readings' 99th-percentile size (16 characters): 7,151 characters, about 3,900 tokens. A format at the entry limit (29 predicted entries), same trial and item size: 17,709 characters, about 9,700 tokens, fits. Every item of the longest saved size (32 characters): 32,760 characters, about 18,000 tokens, does not fit; such a reply is cut, fails validation and, after its correction, leaves the reading without a result. |
| Comparison | Thinking budget 8,000 (`COMPARISON_THINKING_BUDGET`); reply room 8,256 (`COMPARISON_REPLY_TOKENS`). The largest, 29 × 32 = 928 claims, is 6,509 JSON characters and fits even at one character per token. |
| Corrections | One for an invalid reply of either request. A transport failure gets none. |
| Weights | n stated answers, v of them "no" (summed over the steps per step): ε^v by count, ε^(v/n) by share (1 when n = 0), ε ∈ {0.5, 0.1, 0.01} ([weights](reading-weights.md#weights)) |
| Rows | `structured_predictive_check_per_step_by_{count,share}_eps_<ε>/<row>` and `structured_predictive_check_rolled_forward_by_{count,share}_eps_<ε>/<row>`: six weightings each, 17 rows each ([rows](reading-weights.md#rows)) |
| Readings checked | Every valid reading of a trial with an environment ([reading weights](reading-weights.md#weights)) |
| `mental_states/structured_predictive_check_per_step.json` | Per trial, per format, each reading: its steps (asked picture, predictions, claims, answers, error), v and n; or the reason it has none |
| `mental_states/structured_predictive_check_rolled_forward.json` | Per trial, per format, each reading: its predictions, claims, answers, v and n; or the reason it has none |
| `diagnostics.json` | `invalid_structured_predictive_check_per_step`, `invalid_structured_predictive_check_rolled_forward`: the reading has no predicted entry or its format no entry with an actor; or a prediction or comparison reply invalid after its correction or failed in transport (per step: the first failed step, named) |

## Requests and input tokens {#cost}

All trials, without corrections. At most: 15 readings per trial. Estimated: the mean valid readings per trial of the saved runs before 2026-12-01 (older format design), every trial with an environment, every reading with a predicted and an agent entry, every step with a claim (in those runs 288 of 351 `wu1`, 329 of 347 `wu2` and 837 of 1,059 `baker1` readings have both kinds of entry). Input tokens on the same basis: half the estimated requests are predictions and half comparisons, each at the mean of its kind measured on those 288, 329 and 837 readings, every prediction and every comparison with a claim (the reading's own values at the asked pictures stand in for the predictions). Each request is built with this code from the reading, each entry that is per picture stretched to the current frames, and counts pictures × 1,060 + prose characters / 4 + JSON characters / 1.82, as for the [other checks](reading-weights.md#requests). Output tokens not estimated: each request may think up to 8,000 tokens.

| Task | Trials | Frames | Steps (Σ frames − 1) | Per step: 2 per step and reading, at most / estimated | Input tokens | Rolled forward: 2 per reading, at most / estimated | Input tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wu1` | 24 | 9–12 | 238 | 7,140 / 6,962 | 11.1 M | 720 / 702 | 5.1 M |
| `wu2` | 24 | 15–22 | 471 | 14,130 / 13,620 | 21.0 M | 720 / 694 | 9.0 M |
| `aboody1`, `aboody2` | 19, 18 | 1 | 0 | refused | | refused | |
| `baker1` | 73 | 2–33 | 936 | 28,080 / 27,157 | 75.1 M | 2,190 / 2,118 | 22.2 M |
| All | 121 | | 1,645 | 49,350 / 47,739 | 107.2 M | 3,630 / 3,514 | 36.3 M |

### Per-step requests per trial {#per-trial}

For a smaller run, give `run_task` and `infer_mental_states` the same `--trials ID ...` and `--ablations structured_predictive_check_per_step` to `infer_mental_states`. Requests per trial at most 2 × 15 × (frames − 1); input tokens per trial 15 × (frames − 1) × (mean prediction + mean comparison), the means measured as above over the trials with that frame count.

| Task | Frames | Trials | Requests per trial | Input tokens per trial |
| --- | --- | --- | --- | --- |
| `wu1` | 9 | 13, 17, 18, 19, 20, 21, 22 | 240 | 0.38 M |
| `wu1` | 11 | 8, 11, 12, 23, 24 | 300 | 0.49 M |
| `wu1` | 12 | 1, 2, 3, 4, 5, 6, 7, 9, 10, 14, 15, 16 | 330 | 0.53 M |
| `wu2` | 15 | 9 | 420 | 0.65 M |
| `wu2` | 17 | 10 | 480 | 0.73 M |
| `wu2` | 19 | 6, 16, 19, 21, 24 | 540 | 0.83 M |
| `wu2` | 21 | 2, 4, 7, 8, 13, 18 | 600 | 0.89 M |
| `wu2` | 22 | 1, 3, 5, 11, 12, 14, 15, 17, 20, 22, 23 | 630 | 0.99 M |
| `baker1` | 2 | scenario-75, -76, -77, -78 | 30 | 0.08 M |
| `baker1` | 4 | scenario-05, -18, -27, -35, -42, -50, -55, -56, -57, -58 | 90 | 0.25 M |
| `baker1` | 7 | scenario-14, -32 | 180 | 0.50 M |
| `baker1` | 8 | scenario-67, -68, -69, -70 | 210 | 0.58 M |
| `baker1` | 9 | scenario-01, -16, -40, -49 | 240 | 0.66 M |
| `baker1` | 10 | scenario-10, -21, -30, -37, -45, -52, -63, -64, -65, -66 | 270 | 0.74 M |
| `baker1` | 13 | scenario-09, -29 | 360 | 0.99 M |
| `baker1` | 14 | scenario-59, -60, -61, -62 | 390 | 1.08 M |
| `baker1` | 15 | scenario-06, -19, -43, -51 | 420 | 1.16 M |
| `baker1` | 16 | scenario-15, -24, -33, -39, -48, -54, -73, -74 | 450 | 1.25 M |
| `baker1` | 19 | scenario-04, -13, -23, -26, -31, -38 | 540 | 1.50 M |
| `baker1` | 21 | scenario-02, -41, -46, -53 | 600 | 1.64 M |
| `baker1` | 25 | scenario-08, -20, -28, -36 | 720 | 1.98 M |
| `baker1` | 27 | scenario-07, -44 | 780 | 2.18 M |
| `baker1` | 31 | scenario-03, -17, -25, -34 | 900 | 2.51 M |
| `baker1` | 33 | scenario-47 | 960 | 2.71 M |
