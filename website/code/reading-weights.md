# Reading weights (ablations)

The model gives a format's valid readings equal weight ([components 4–8](bayesian-inference.md#per-trial)). Two ablations, off by default, replace these weights: `infer_mental_states <task> --ablations rule_check behaviour_explanation` (either or both). Each recomputes every row of the model offline from the per-reading records already computed (each reading's P(a ∣ m, z), posterior and P(a ∣ z)); neither sends a key-step or likelihood request.

## Weights {#weights}

| Ablation | Weight w of one reading | Weightings (row prefix) |
| --- | --- | --- |
| `rule_check` (component 2) | From its [rule check](#rule-check): n stated answers, v of them "no" (a rule broken). By count w = ε^v; by share w = ε^(v/n), and w = 1 when n = 0. | `rule_check_by_count_eps_<ε>` and `rule_check_by_share_eps_<ε>`, ε ∈ {0.5, 0.1, 0.01}: six, all from the same answers |
| `behaviour_explanation` (the teammate's suggestion) | w ∝ P(a ∣ z) = Σₘ P(m) P(a ∣ m, z), the reading's marginal likelihood at γ = 1 as computed for the model; graded, no ε | `behaviour_explanation` |

| Rule | Detail |
| --- | --- |
| Renormalized | Over the format's readings in the trial that have a weight and a posterior. Computed from log w relative to the largest, so that ε^v does not underflow to zero for a few hundred answers. |
| No result | A reading whose check request or reply failed, or whose trial has no rules, gets no weight in that ablation's rows and is recorded as a failure; it is never given a neutral weight. A format with no reading left has no posterior in those rows. |
| Breaking rules | Only lowers the reading's weight; the reading is never read again. |
| Recomputed | With the new weights: each format's posterior at every γ, and P(a ∣ R), the weighted mean of P(a ∣ z); then V(R) = log P(a ∣ R) − λ · C(R), its weights and the best format at every λ. |

## Rule check (component 2) {#rule-check}

Runs in `infer_mental_states` once each trial's environment exists, after the likelihood requests. Answers are stated "yes" or "no" after thinking; there is no letter-probability variant.

| Request | Input | Asked for | Valid reply |
| --- | --- | --- | --- |
| Rules, one per trial | Instruction text (pictures not shown) and the trial's [environment](bayesian-inference.md#per-trial), the text the states are proposed from | The task's physical rules, each a question answered "yes" when the rule is followed and "no" when it is broken, answerable from a written description. Several pictures: rules every step from one picture to the next must obey, e.g. how far something can move in one step or what nothing can pass through. One picture: rules the picture must obey, e.g. where something can be or what cannot overlap. `{"rules":["..."]}` | 1–10 distinct nonempty texts |
| Check, one per reading | Text only, no instruction text: the whole reading (each object with its cue, the frame, every entry with its value and definition, as the key-step request shows it; not the situation texts without hindsight) and the numbered rules | Several pictures: every rule for every step from picture t to t + 1, `{"steps":[{"from":0,"to":1,"answers":["..."]}]}`. One picture (egg hunt, pirates): every rule once, `{"answers":["..."]}`. A value given as undetermined breaks no rule. | One item per step, in order, with its `from` and `to`; one answer per rule, exactly `yes` or `no` |

| Setting | Value |
| --- | --- |
| Thinking | Both requests: budget 8,000 (the state proposal's), `max_tokens` 8,256 (budget + 256 for the JSON); JSON reply; one correction for an invalid reply, as for the key steps. A transport failure gets no correction. |
| Requests per trial | 1 + number of readings (at most 1 + 15), each with at most one correction. A trial without an environment gets none. |
| `mental_states/rule_check.json` | Per trial: the rules, or null with the reason; per format, each reading's answers, v and n, or the reason it has none. |
| `mental_states/reading_weights.json` | Per weighting: each reading's renormalized weight by format and trial (null: no weight), and each trial's value choices as in `value.json`. |
| `diagnostics.json` | `no_rules` (trial without an environment, or rules reply invalid after its correction or failed in transport) and `invalid_rule_check` (one reading's check). |

Requests over all trials, 1 + readings per trial, without corrections: at most, with 15 readings per trial; estimated, with the mean readings per trial of the saved runs before 2026-12-01 (older format design).

| Task | Trials | Pictures per trial | Requests, at most | Requests, estimated |
| --- | --- | --- | --- | --- |
| `wu1` | 24 | 9–12 | 384 | 375 |
| `wu2` | 24 | 15–22 | 384 | 371 |
| `aboody1` | 19 | 1 | 304 | 302 |
| `aboody2` | 18 | 1 | 288 | 285 |
| `baker1` | 73 | 2–33 | 1,168 | 1,131 |
| All | 158 | | 2,528 | 2,464 |

## Rows {#rows}

| Row (`…/bayesian_per_trial_key_steps`) | Interpretation |
| --- | --- |
| `<weighting>/<row>` | Every row of the model (`<format>`, `value_weighted_lambda_<λ>`, `best_by_value_lambda_<λ>`) with that weighting's reading weights, e.g. `rule_check_by_share_eps_0.1/value_weighted_lambda_0`: 17 rows for each of the seven weightings. |

`coverage.json` lists each weighting's unavailable formats by trial under `<weighting>/bayesian_per_trial_key_steps`; `summary.md` gives trials without prediction for every row. With `fitted_gamma` each of these rows also gets `_fitted_sharpness`.
