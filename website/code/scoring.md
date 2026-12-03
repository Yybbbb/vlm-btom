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
| `key_steps.py` | `request_steps`, `rate`, `mixed` | Ask for a reading's key steps, score each state's probability of the moves made from option log-probabilities, and return posteriors and P(a ∣ R), the readings mixed by their weights. |
| `rule_check.py` | `check_trials` | [Rule-check](rule-check.md) ablation (component 2): each trial's rules, each reading's yes/no answers, and v and n per reading. |
| `picture_agreement.py` | `claims`, `check_trials` | [Picture-agreement](picture-agreement.md) ablation (component 3): each reading's claims, its yes/no answers against the pictures, and v and n per reading. |
| `whole_reading_match.py` | `check_trials` | [Whole-reading match](whole-reading-match.md) ablation (the A/B check): each reading's P(Yes) that it matches the pictures. |
| `structured_predictive_check.py` | `entry_roles`, `described_state`, `prediction_prompt`, `run_trials`, `check_trials` | [Structured predictive-check](predictive-check.md#structured) ablations (component 3), per step and rolled forward: each reading's predictions, their claims, the yes/no answers against the pictures, and v and n per reading. The entry roles, the state text and the scheduling of both modes are shared with the free-text check. |
| `free_text_predictive_check.py` | `prediction_prompt`, `comparison_prompt`, `check_trials` | [Free-text predictive-check](predictive-check.md#free-text) ablations (component 3), per step and rolled forward: each reading's descriptions of later pictures, the yes/no answers against the pictures, and v and n per reading. |
| `reweighting.py` | `answer_counts`, `check_weightings`, `match_weighting`, `behaviour_weighting`, `rule_check_combinations`, `reweighted` | Reading-weight ablations: weights ε^v or ε^(v/n), P(Yes) or P(a ∣ z), and the rule check's combined with a component 3 check's, renormalized within a format; the formats' models mixed again with them. |
| `likelihood_designs.py` | `check_kinds`, `rate` | [Likelihood-design](bayesian-inference.md#likelihood-designs) ablations (component 6c): each reading's key steps scored again by elimination, by move kind or by yes or no, from the model's key steps, situations and states, with the model's question (`key_steps.step_question`) and the whole-reading match's yes/no scoring (`whole_reading_match.yes_probability`); posteriors and P(a ∣ R) as in `key_steps.rate`. |

A missing input, a transport failure or an option letter outside the top log probabilities leaves the answer missing (null); it is counted in the diagnostics and left out of scoring.

Questions on different scales are never pooled. When every question shares one scale (Wu, Aboody), scores have a pooled scope; otherwise each group whose questions share a scale is a headline scope (food trucks: desire on 1–7 and belief as probabilities). Summaries show the headline scopes with intervals, then each question.

## Participant comparisons

Neither runner requests paired contrasts. Align human means and references by trial and query. For distribution groups, subtract the scale minimum and divide by the within-group sum. Use 10,000 bootstrap draws of whole trials for correlation and MAE intervals, and use 1,000 participant splits to estimate agreement.

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `metrics.py` | `corrected_correlation`, `participant_halves`, `participant_means` | Average available ratings per question and split participants into halves to estimate agreement. |
| `scoring.py` | `score` | Compare each predictor with human judgments over its own finite observations, using shared bootstrap trial indices. |
