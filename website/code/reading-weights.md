# Reading weights (ablations)

The model gives a format's valid readings equal weight ([components 4–8](bayesian-inference.md#per-trial)). Six ablations, off by default, replace these weights: `infer_mental_states <task> --ablations rule_check picture_agreement whole_reading_match structured_predictive_check_per_step structured_predictive_check_rolled_forward behaviour_explanation` (any of them; the egg hunt and pirates refuse the two predictive checks). Each recomputes every row of the model offline from the per-reading records already computed (each reading's P(a ∣ m, z), posterior and P(a ∣ z)); none sends a key-step or likelihood request. The checks' requests are on their own pages: [rule check](rule-check.md), [picture agreement](picture-agreement.md), [whole-reading match](whole-reading-match.md), [predictive check](predictive-check.md).

## Weights {#weights}

| Ablation | Weight w of one reading | Weightings (row prefix) |
| --- | --- | --- |
| `rule_check` (component 2) | From its [rule check](rule-check.md): n stated answers, v of them "no" (a rule broken). By count w = ε^v; by share w = ε^(v/n), and w = 1 when n = 0. | `rule_check_by_count_eps_<ε>` and `rule_check_by_share_eps_<ε>`, ε ∈ {0.5, 0.1, 0.01}: six, all from the same answers |
| `picture_agreement` (component 3) | From its [picture agreement](picture-agreement.md): n claims answered, v of them "no" (the pictures do not show the claim). ε^v or ε^(v/n) as for the rule check. | `picture_agreement_by_count_eps_<ε>` and `picture_agreement_by_share_eps_<ε>`: six |
| `structured_predictive_check_per_step`, `structured_predictive_check_rolled_forward` (component 3) | From its [predictive check](predictive-check.md): n predicted values answered, v of them "no" (the picture does not show the prediction), per step summed over the steps. ε^v or ε^(v/n) as for the rule check. | `<ablation>_by_count_eps_<ε>` and `<ablation>_by_share_eps_<ε>`: six each |
| `whole_reading_match` (the A/B check) | w = P(Yes) from its [whole-reading match](whole-reading-match.md): "Yes" normalized over the two letters in each option order, averaged over the two orders; graded, no ε | `whole_reading_match` |
| `behaviour_explanation` | w ∝ P(a ∣ z) = Σₘ P(m) P(a ∣ m, z), the reading's marginal likelihood at γ = 1 as computed for the model; graded, no ε | `behaviour_explanation` |

| Rule | Detail |
| --- | --- |
| Readings checked | Every valid reading of a trial with an environment, also readings without a posterior: their answers are kept for studying the check and change no row. A trial without an environment has no states and no rows; its readings are not checked. |
| Renormalized | Over the format's readings in the trial that have a weight and a posterior, from log w relative to the largest, so the largest never underflows. A reading far below the largest can still get a weight too small to represent; `reading_weights.json` writes it as 0.0. |
| No result | A reading whose check request or reply failed (for the rule check also: its trial has no rules; for the predictive check also: the reading has no entry without an actor recorded per picture or as a collection with one item per picture, or its format has none with an actor) gets no weight in that ablation's rows and is recorded as a failure; it is never given a neutral weight. A format with no reading left has no posterior in those rows. |
| Failing a check | Only lowers the reading's weight; the reading is never read again. |
| Recomputed | With the new weights: each format's posterior at every γ, and P(a ∣ R), the weighted mean of P(a ∣ z); then V(R) = log P(a ∣ R) − λ · C(R), its weights and the best format at every λ. |

## Rows {#rows}

| Row (`…/bayesian_per_trial_key_steps`) | Interpretation |
| --- | --- |
| `<weighting>/<row>` | Every row of the model (`<format>`, `value_weighted_lambda_<λ>`, `best_by_value_lambda_<λ>`) with that weighting's reading weights, e.g. `picture_agreement_by_share_eps_0.1/value_weighted_lambda_0`: 17 rows for each weighting (26 weightings with every ablation on; at most 14 in the egg hunt and pirates, which refuse the predictive check). |

| File (`mental_states/`) | Contents |
| --- | --- |
| `reading_weights.json` | Per weighting: each reading's renormalized weight by format and trial (null: left out, with no result or no posterior; 0.0: too small to represent), and each trial's value choices as in `value.json`. |
| `coverage.json` | Each weighting's unavailable formats by trial, under `<weighting>/bayesian_per_trial_key_steps`. |
| `summary.md` | Trials without prediction for every row. With `fitted_gamma` each of these rows also gets `_fitted_sharpness`. |

## Requests {#requests}

The rule check, picture agreement and the predictive check's comparison send thinking requests with a JSON reply and `max_tokens` = budget + 256; the predictive check's prediction sends `max_tokens` 12,000 ([settings](predictive-check.md#settings)). On this service `max_tokens` bounds the reply after thinking, not thinking and reply together (stored replies that stopped at `max_tokens` have completion tokens = reasoning + `max_tokens`), so the reply has room for budget + 256 tokens (12,000 for the prediction). The whole-reading match is an option question without thinking.

Requests over all trials, without corrections: at most, with 15 readings per trial; estimated, with the mean readings per trial of the saved runs before 2026-12-01 (older format design), every trial having an environment (for the predictive check also every reading checkable and every step with a claim). Input tokens and per-trial counts of the predictive check: [requests and input tokens](predictive-check.md#cost).

| Task | Trials | Pictures per trial | Rule check, 1 + readings per trial: at most / estimated | Picture agreement, 1 per reading | Whole-reading match, 2 per reading | Predictive check per step, 2 per step and reading | Predictive check rolled forward, 2 per reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wu1` | 24 | 9–12 | 384 / 375 | 360 / 351 | 720 / 702 | 7,140 / 6,962 | 720 / 702 |
| `wu2` | 24 | 15–22 | 384 / 371 | 360 / 347 | 720 / 694 | 14,130 / 13,620 | 720 / 694 |
| `aboody1` | 19 | 1 | 304 / 302 | 285 / 283 | 570 / 566 | refused | refused |
| `aboody2` | 18 | 1 | 288 / 285 | 270 / 267 | 540 / 534 | refused | refused |
| `baker1` | 73 | 2–33 | 1,168 / 1,132 | 1,095 / 1,059 | 2,190 / 2,118 | 28,080 / 27,157 | 2,190 / 2,118 |
| All | 158 | | 2,528 / 2,465 | 2,370 / 2,307 | 4,740 / 4,614 | 49,350 / 47,739 | 3,630 / 3,514 |
