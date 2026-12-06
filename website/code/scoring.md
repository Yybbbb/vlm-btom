# Scoring

| Baseline | Inputs |
| --- | --- |
| `forced_choice` (VLM alone) | The VLM-alone baseline: every frame and the question picture, sent by `run_task --send-baseline-requests`. With the rating-agreement ablation, the same forced choice also rates each valid reading's text. |
| `constant` (Random) | The proposal's floor, with no request: each question's scale midpoint, or 1/n for each of the n questions of a distribution group. Summaries label it Random (constant). |

Run `python -m vlmbtom.commands.infer_mental_states <task>` on the saved format readings. The inference summary reports point estimates and finite trial–question counts. Bootstrap intervals accompany estimates in `metrics.json`. [Inference inputs](bayesian-inference.md)

## Readouts {#readouts}

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `inputs.py` | `stimulus`, `with_question`, `measure_inputs` | Label every frame (Frame 0, …) and the question picture (Question picture) of a trial with their caption; a text goes after the question picture. Format proposals and readings use the same pictures. Each trial's inputs are rated on that trial's questions. |
| `forced_choice.py` | `choices`, `trial_choices`, `header`, `rate` | Average two option orders to map endpoint choices to a rating. For a distribution, score all options together. `trial_choices` gives a trial's questions as participants saw them: a food-truck trial's own wording, otherwise the task's. |
| `bayesian.py` | `prepare_in_situation`, `thinking_json`, `format_posteriors`, `posterior_answers` | Propose a trial's states and priors from its environment; validate a thinking reply with one correction (reply room budget + 256 unless given); Bayes per format; expected answers. |
| `mental_states.py` | `prepare`, `probability_scores` | Components 4–5 and the state scores once per task (variables and levels, enumerated states, priors from option probabilities, state scores over three runs, order checks), archived; the state scores' control. |
| `likelihood.py` | `rate`, `rate_verbal`, `mixed` | Component 6: P(Yes) per state and reading; the five-level control; posteriors and P(a ∣ R), the readings mixed by their weights. |

The [ablations of components 0–3](reading-weights.md) are in `src/vlmbtom/ablations_0_3/`.

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `key_steps.py` | `trial_environments` | The rule check's environment, from each reading's key steps (only with `rule_check`). |
| `rule_check.py` | `check_trials` | [Rule-check](rule-check.md) ablation (component 2): each trial's rules, each reading's yes/no answers, and v and n per reading. |
| `picture_agreement.py` | `claims`, `check_trials` | [Picture-agreement](picture-agreement.md) ablation (component 3): each reading's claims, its yes/no answers against the pictures, and v and n per reading. |
| `whole_reading_match.py` | `check_trials` | [Whole-reading match](whole-reading-match.md) ablation (the A/B check): each reading's P(Yes) that it matches the pictures. |
| `render_and_compare.py` | `ablation`, `compare_trial`, `consensus`, `log_weights` | [Render-and-compare](render-and-compare.md) ablation (component 3), no requests: each reading's translated scene drawn and compared with the pictures, or compared leaf by leaf with the consensus of the other formats or the true scene; errors, weights, counts and eighteen rows per translation mode. |
| `reweighting.py` | `answer_counts`, `check_weightings`, `match_weighting`, `behaviour_weighting`, `rule_check_combinations`, `reweighted` | Reading-weight ablations: weights ε^v or ε^(v/n), P(Yes) or P(a ∣ z), and the rule check's combined with a component 3 check's, renormalized within a format; the formats' models mixed again with them. |
| `format_choice.py` | `value_score`, `rating_agreement` | Component 0's ablations: the formats weighted or chosen by V(R), or the format of the rating-agreement choice ([format choice](reading-weights.md#format-choice)). |
| `reading_weights.py` | `run_check`, `weighted_rows`, `behaviour_explanation`, `combinations` | Components 2–3's ablations: ask a check about the main model's readings, turn its results into weightings and recompute the main model's row with each ([weights](reading-weights.md#weights)). |
| `report.py` | `write`, `write_overview` | Score every row as the main model is, with its paired difference from the main model; `summary.md`, `summary.json` and the overview `ablations_0_3.md` ([rows and outputs](reading-weights.md#rows)). |

A missing input, a transport failure or an option letter outside the top log probabilities leaves the answer missing (null); it is counted in the diagnostics and left out of scoring.

Questions on different scales are never pooled. When every question shares one scale (Wu, Aboody), scores have a pooled scope; otherwise each group whose questions share a scale is a headline scope (food trucks: desire on 1–7 and belief as probabilities). Summaries show the headline scopes with intervals, then each question.

## Participant comparisons

Neither runner requests paired contrasts. Align human means and references by trial and query. For distribution groups, subtract the scale minimum and divide by the within-group sum. Use 10,000 bootstrap draws of whole trials for correlation and MAE intervals, and use 1,000 participant splits to estimate agreement.

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `metrics.py` | `corrected_correlation`, `participant_halves`, `participant_means` | Average available ratings per question and split participants into halves to estimate agreement. |
| `scoring.py` | `score` | Compare each predictor with human judgments over its own finite observations, using shared bootstrap trial indices. |
