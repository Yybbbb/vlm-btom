# Ablations of components 0–3

The main model mixes the five formats with equal weights and gives a format's valid readings equal weight ([components 4–8](bayesian-inference.md#per-trial)). The ablations of components 0–3 replace one of these and are run on the main model's saved inference, after `run_task` and `infer_mental_states`:

```sh
uv run --no-sync python -m vlmbtom.commands.run_ablations_0_3 [<task> ...] --ablations <ablation> ...
```

The tasks default to the main model's five (`wu1`, `wu2`, `aboody1`, `aboody2`, `baker1`); `--ablations` defaults to `value_score behaviour_explanation`, which send no requests. `--run NAME` names the run ([resume](../experiments.md#resume-a-crashed-run)). Thinking follows `VLM_THINKING`, which also picks the main model read (`outputs/models/<model>[-thinking]/<task>/mental_states/`, never written). The code is in `src/vlmbtom/ablations_0_3/`.

| `--ablations` | Component | Replaces | Rows | Requests |
| --- | --- | --- | --- | --- |
| `value_score` | 0 | The formats' equal mixing | `value_weighted_lambda_<λ>`, `best_by_value_lambda_<λ>`: 12 ([format choice](#format-choice)) | None |
| `rating_agreement` | 0 | The formats' equal mixing | `chosen_by_rating_agreement` | None here; run `run_task --ablations rating_agreement` first |
| `rule_check` | 2 | The readings' equal weights | 6 ([weights](#weights)) | One key-step request per reading, one rules request per trial, one check request per reading ([rule check](rule-check.md)) |
| `picture_agreement` | 3 | The readings' equal weights | 6 | One per reading with a claim ([picture agreement](picture-agreement.md)) |
| `whole_reading_match` | 3 | The readings' equal weights | 1 | Two per reading ([whole-reading match](whole-reading-match.md)) |
| `behaviour_explanation` | | The readings' equal weights | 1 | None |
| `rule_check` with `picture_agreement` or `whole_reading_match` | 2 and 3 | The readings' equal weights | 6 for each pair ([combinations](#combinations)) | None beyond the two checks' |

Every row is the main model's row (`all_formats_mixed`, γ = 1) recomputed from the main model's saved component 6 records, states and priors with the main model's own code, with only what the ablation replaces changed; a trial with no usable reading in any format is predicted from the prior (`prior_fallback`), as the main model is. Each row is then compared with the main model ([rows and outputs](#rows)).

## Format choice (component 0) {#format-choice}

| Ablation | Rows | Rule |
| --- | --- | --- |
| `value_score` | `value_weighted_lambda_<λ>`, `best_by_value_lambda_<λ>`, λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1} | Component 0's value score V(R) = log P(a ∣ R) − λ · C(R): P(a ∣ R) is the mean over a format's readings of Σₘ P(m) P(a ∣ m, z) at γ = 1, from the main model's likelihood records; C(R) is the format's number of entries. `value_weighted` weights the formats by the renormalized exp(V(R)); `best_by_value` takes the format with the highest V(R), ties going to fewer entries, then the name. The λ = 0 weighted row is the "weight the tables by the sum of prior × likelihood" control; the likelihoods are not normalized over the possible behaviours, so that sum is not comparable between tables and it is a control only. |
| `rating_agreement` | `chosen_by_rating_agreement` | The format `run_task`'s [rating-agreement choice](format-choice.md#rating-agreement) picked for the trial; the row is that format's posterior. A trial with no chosen format, or whose chosen format has no posterior, has no prediction. |

## Weights (components 2–3) {#weights}

| Ablation | Weight w of one reading | Weightings (row names) |
| --- | --- | --- |
| `rule_check` (component 2) | From its [rule check](rule-check.md): n stated answers, v of them "no" (a rule broken). By count w = ε^v; by share w = ε^(v/n), and w = 1 when n = 0. | `rule_check_by_count_eps_<ε>` and `rule_check_by_share_eps_<ε>`, ε ∈ {0.5, 0.1, 0.01}: six, all from the same answers |
| `picture_agreement` (component 3) | From its [picture agreement](picture-agreement.md): n claims answered, v of them "no" (the pictures do not show the claim). ε^v or ε^(v/n) as for the rule check. | `picture_agreement_by_count_eps_<ε>` and `picture_agreement_by_share_eps_<ε>`: six |
| `whole_reading_match` (the A/B check, component 3) | w = P(Yes) from its [whole-reading match](whole-reading-match.md): "Yes" normalized over the two letters in each option order, averaged over the two orders; graded, no ε | `whole_reading_match` |
| `behaviour_explanation` | w ∝ P(a ∣ z) = Σₘ P(m) P(a ∣ m, z), the reading's marginal likelihood at γ = 1 in the main model's records; graded, no ε | `behaviour_explanation` |

| Rule | Detail |
| --- | --- |
| Readings checked | Every valid reading of the main model's `run_task` run, also readings without a posterior: their answers are kept for studying the check and change no row. Picture agreement and the whole-reading match check every trial; the rule check, every trial with an environment. |
| Renormalized | Over the format's readings in the trial that have a weight and a posterior, from log w relative to the largest, so the largest never underflows. A reading far below the largest can still get a weight too small to represent; `reading_weights.json` writes it as 0.0. |
| No result | A reading whose check request or reply failed (for the rule check also: its trial has no rules) gets no weight in that ablation's rows and is recorded as a failure; it is never given a neutral weight. A format with no reading left has no posterior in those rows. |
| Failing a check | Only lowers the reading's weight; the reading is never read again. |
| Recomputed | With the new weights: each format's posterior at γ = 1, then the five formats mixed with equal weights, as in the main model. |

## Combinations {#combinations}

When `rule_check` and a component 3 check (`picture_agreement` or `whole_reading_match`) are run in the same invocation, each reading also gets the product of its two weights. No request is added: both weights are those already computed.

| Rule | Detail |
| --- | --- |
| Weight | w = w_rule · w_check (log w = log w_rule + log w_check), renormalized over the format's readings as [above](#weights) |
| Pairing | Matching weightings only: by count with by count, by share with by share, the same ε; six. The whole-reading match has no counting and no ε: each of the rule check's six with P(Yes), six. |
| No result | A reading without a result in either check gets no weight in the combination. |
| Not combined | Behaviour weighting; the two component 3 checks with each other. |

| Weighting (row name) | Its two weights |
| --- | --- |
| `rule_check_and_picture_agreement_by_count_eps_<ε>`, `rule_check_and_picture_agreement_by_share_eps_<ε>` | `rule_check_by_count_eps_<ε>` and `picture_agreement_by_count_eps_<ε>`; by share likewise |
| `rule_check_by_count_eps_<ε>_and_whole_reading_match`, `rule_check_by_share_eps_<ε>_and_whole_reading_match` | That rule-check weighting and `whole_reading_match` |

With every reading-weight ablation run together there are 26 reading-weight rows: 14 single (rule check 6, picture agreement 6, whole-reading match 1, behaviour weighting 1) and 12 combinations.

## Rows and outputs {#rows}

| Row | Interpretation |
| --- | --- |
| `main_model` | The main model's saved row (`format_choice/all_formats_mixed/bayesian`), the reference of every comparison. |
| `<weighting>` | The main model's row with that weighting's reading weights, e.g. `picture_agreement_by_share_eps_0.1`. |
| `value_weighted_lambda_<λ>`, `best_by_value_lambda_<λ>`, `chosen_by_rating_agreement` | The main model's row with the formats combined or chosen as [above](#format-choice). |

Every row is scored as the main model is ([scoring](scoring.md)): per question and headline scope, n, Pearson r, mean absolute error and R² (= r²), with 95% intervals from 10,000 bootstrap draws over trials (seed 0); Wu also reports r separately for red's failures and successes. Each row also gets its paired difference from the main model over the same draws, the row minus the main model, so a positive Δr or a negative ΔMAE is what the ablation gains. An ablation whose rows were all saved by an earlier run is scored again beside the ones run now.

| File (`outputs/models/<model>[-thinking]/<task>/ablations_0_3/`) | Contents |
| --- | --- |
| `<row>/ratings.json` | The row: the trial IDs and one answer dict (or null) per trial. |
| `rule_check/checks.json`, `picture_agreement/checks.json`, `whole_reading_match/checks.json` | The check's records, described on its page. |
| `rule_check/environments.json` | Each trial's environment (null without one). |
| `<ablation>/reading_weights.json` | Reading-weight ablations, and the combinations under `rule_check_and_picture_agreement/` and `rule_check_and_whole_reading_match/`: per weighting, each reading's renormalized weight by format and trial (null: left out, with no result or no posterior; 0.0: too small to represent). |
| `value_score/value.json` | Per trial and format: P(a ∣ R), entry count C(R), and for each λ the value V(R), the renormalized exp(V(R)) and the best format. |
| `rating_agreement/choices.json` | Each trial's chosen format (null where none was chosen). |
| `summary.md`, `summary.json` | Every row's scores, then every row's paired difference from the main model. |
| `metrics.json`, `references.json`, `split_half.json` | As for the main model ([scoring](scoring.md)). |
| `diagnostics.json` | Failures: `no_environment` (rule check), `no_rules`, `invalid_rule_check`, `invalid_picture_agreement`, `invalid_whole_reading_match`, `no_rating_agreement_choice`, `rating_agreement_choice_not_inferred`, `prior_fallback`, `zero_distribution_mass`. |

`outputs/models/<model>[-thinking]/ablations_0_3.md` lists every task's paired differences with both rows' r and MAE.

`--pilot N` (only for `rule_check`, `picture_agreement` and `whole_reading_match`) asks the first N trials of each task, writes the checks' outputs and `diagnostics.json` to `<task>/ablations_0_3/pilot/<ablation>/`, prints how many readings each check answered and scores nothing; a full run given the pilot's `--run` reuses its stored replies.

## Requests {#requests}

The key steps, the rule check and picture agreement send thinking requests with a JSON reply and `max_tokens` = budget + 256 (key steps 3,000 + 256; rule check and picture agreement 8,000 + 256). On this service `max_tokens` bounds the reply after thinking, not thinking and reply together (stored replies that stopped at `max_tokens` have completion tokens = reasoning + `max_tokens`), so the reply has room for budget + 256 tokens. The whole-reading match is an option question without thinking.

Requests over all trials, without corrections: at most, with 15 readings per trial; estimated, with the mean readings per trial of the saved runs before 2026-12-01 (older format design), every trial having an environment.

| Task | Trials | Pictures per trial | Rule check: key steps 1 per reading, rules 1 per trial, check 1 per reading: at most / estimated | Picture agreement, 1 per reading | Whole-reading match, 2 per reading |
| --- | --- | --- | --- | --- | --- |
| `wu1` | 24 | 9–12 | 744 / 726 | 360 / 351 | 720 / 702 |
| `wu2` | 24 | 15–22 | 744 / 718 | 360 / 347 | 720 / 694 |
| `aboody1` | 19 | 1 | 589 / 585 | 285 / 283 | 570 / 566 |
| `aboody2` | 18 | 1 | 558 / 552 | 270 / 267 | 540 / 534 |
| `baker1` | 73 | 2–33 | 2,263 / 2,191 | 1,095 / 1,059 | 2,190 / 2,118 |
| All | 158 | | 4,898 / 4,772 | 2,370 / 2,307 | 4,740 / 4,614 |
