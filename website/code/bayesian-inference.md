# From behaviour to a rating

`run_task` writes the readings; `infer_mental_states` runs components 4–8 on them. Use the same model for both runs and replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

Inference reads `ratings.json` and `representation/` of the `run_task` run and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings. It uses every trial of the task, with no development or held-out split; `baker2` names no agent and has no inference.

## Components 4–8 {#per-trial}

Thinking follows the global switch `VLM_THINKING` (default off; [setup](../setup.md)): components 4, 5 (priors), the state scores and the main likelihood (`joint_percent`) think when it is on; the option questions of the `yes_no` control never do, since their letters are read from the first output token. Every request carries the shared sampling parameters (temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5, repetition_penalty 1.0).

| Component | Who | Input and computation |
| --- | --- | --- |
| 4 · Variables and levels | VLM | Once per task, text only: the instruction text (pictures not shown) and each question's wording, scale and end labels; no pictures, no readings. Lists the variables of the agent's mental state and the mutually exclusive levels of each; the prompt asks that the variables decide every question's answer and tell apart whatever the questions could rank differently (e.g. a full ranking of the options, not only the favourite), and that every level be a concrete state the agent itself could be in: no level for the participant's uncertainty (such as "unsure"), no description of how the ratings could be spread, no scale labels or numbers copied. Code checks structure only: 1–4 variables, 2–10 levels each, at most 48 combinations (the plan's tasks need at most 6 levels and 18 states), with up to 3 attempts. |
| Enumerated states | Code | Every combination of levels, one per variable, is a state. |
| 5 · Priors | VLM + code | One request per variable, the instruction text only (no pictures, no readings): in all the trials of this experiment, before any behaviour is seen, what share of trials has the agent at each level; a whole-number percentage from 1 to 99 per level, adding up to 100. Code checks that every level appears once, each is 1–99 and they add up to 100 (±0.5), and asks again up to 3 times; three runs (repeats 0, 1, 2, each at its own position), each normalized, averaged. A state's prior is the product of its levels' probabilities, normalized. Option probabilities are not read: one question over all levels put nearly all mass on one level (pilot, 2026-12-02); written this way the priors came out close to uniform in every task. |
| State scores | VLM + code | Once per task, text only: given the variables and levels, the VLM says which variables each question asks about (one, or two jointly) and writes each level's (or each combination's) answer on the question's scale. Three runs (repeats 0, 1, 2, each at its own position), each with up to 3 attempts; code looks up each state's score in every valid run and averages. |
| Order checks | Code | Listed for a person to read, never corrected, in `states.json` (`checks`) and `diagnostics.json` (`state_score_check`): `ordered_variable` (along an ordered variable, with the others fixed, scores neither rise nor fall throughout), `constant_question`, `same_top_states` (two questions of a group are highest in exactly the same states), `variables_differ_between_runs`, `failed_score_run`. |
| 6 · Likelihood | VLM | Joint written likelihood (`joint_percent`): one request per reading, text only: the instruction text (pictures not shown), the whole reading and every state listed (S1…Sn, in an order shuffled with a seed from the reading text). The VLM first writes what the agent did (`behaviour`) and what it could have done instead (`alternatives`), then for each state on its own the percent chance that an agent in that state acts as described rather than as the alternatives (whole numbers 1–99, not adding up to 100). A reading that does not show the behaviour sets `shows_behaviour` false and takes no part in the posterior (diagnostic `no_behaviour_in_reading`). Code checks that every state appears once with 1–99 and asks again up to 3 times; likelihood = percent ÷ 100. Thinking follows the global switch (budget 3,000, output 2,048). `joint_percent_checks.json` counts readings without the behaviour, readings whose states all got the same percent and readings with exactly one state at 80% or more. |
| 6 · Other likelihoods | VLM | `--likelihood` chooses the main model's likelihood, `joint_percent` by default; with another one the results go to `mental_states_<likelihood>/`, so the default run is not overwritten. The others are ablations: `yes_no`, one request per state and reading: the instruction text, the whole reading and "Suppose this is true of ‹agent›: ‹state›. If so, would ‹agent› act as described above?", options Yes / No, one output token, both option orders, normalized between the two letters and averaged; P(Yes) is the state's likelihood, a state without an answer (a letter outside the top log probabilities, or a transport failure) leaves the reading without a likelihood, and it never thinks. `joint_percent_thinking`: `joint_percent` with thinking always on (budget 3,000), whatever the switch; with the switch on it is the main model itself. `verbal_levels`: the original version's five named levels, one thinking request per reading. |
| 7 · Posterior | Code | Per reading: prior × (likelihood ÷ the reading's largest likelihood)^γ, normalized. A format's readings are averaged with equal weights and the five formats with equal weights (`all_formats_mixed`). The main model takes γ = 1, plain Bayes (dividing by the largest likelihood then only rescales, which normalization undoes). Choosing γ from the human data is the ablation `fitted_gamma`. |
| 8 · Rating | Code | Each question's prediction = Σ posterior × state score; a trial with no usable reading in any format is predicted from the prior in every row, so every trial is scored (diagnostic `prior_fallback`). Distribution questions (the food-truck beliefs) subtract the scale minimum (a difference below zero by at most 10⁻⁹ counts as zero) and divide by the group's sum. |

The task's variables, levels, priors, state-score runs, states and checks are archived in `outputs/models/<model>/<task>/task_states.json`; every later run with that model and task (including `--trials` subsets) reads the archive instead of asking again. An archive whose prompt fingerprint differs from the code's is refused; delete it to ask again. Each run also copies it to `mental_states/states.json`.

| Task | Agent | Likelihood requests per trial (main model) |
| --- | --- | --- |
| `wu1`, `wu2` | the blue player | one per reading (at most 15), up to 3 attempts each |
| `aboody1` | Sarah | same |
| `aboody2` | the pirates | same |
| `baker1` | Harold | same; the `yes_no` control takes states × readings × 2, e.g. at most 540 with 18 states |

| Row (`format_choice/…`) | Interpretation |
| --- | --- |
| `all_formats_mixed/bayesian` | **The main model**: five formats with equal weights, γ = 1 (no human data used). First in `summary.md`, marked main model; `ratings.json` names it under `main` and its likelihood under `likelihood`. |
| `<row>_fitted_gamma` | Ablation `fitted_gamma` only: the same row with γ fitted leave-one-trial-out. |
| `<format>/bayesian` | One format's posterior (control: a single table). |
| `<ablation>/<row>`, `<weighting>/<row>` | Ablations only: every row above under a control or other reading weights. |

Missing parts are recorded in `diagnostics.json` and left empty, never filled: `missing_likelihood` (a state without an answer), `zero_likelihood`, `dropped_reading`, `zero_distribution_mass`; the reading-weight checks add `no_environment` (rule check only), `no_rules`, `invalid_rule_check`, `invalid_picture_agreement`, `invalid_whole_reading_match` and the predictive checks' `invalid_…`. `mental_states/summary.md` gives, per row, question and headline scope, n, Pearson r, mean absolute error, R² (= r², intervals from the squared bootstrap draws) and trials without prediction; the `constant` row shows as Random (constant) ([scoring](scoring.md)). Wu also reports r separately for red's failures and successes.

## Ablations {#ablations}

Every ablation is off by default; turn it on by name with `--ablations`. Its rows appear beside the model's.

| `--ablations` | Rows added | Rule and requests |
| --- | --- | --- |
| `value_score` | `value_weighted_lambda_<λ>/…`, `best_by_value_lambda_<λ>/…` | Component 0's value score V(R) = log P(a ∣ R) − λ · C(R), λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}; P(a ∣ R) is the mean over a format's readings of Σₘ P(m) P(a ∣ m, z), C(R) its entry count. The λ = 0 weighted row is the "weight the tables by the sum of prior × likelihood" control; the likelihoods are not normalized over the possible behaviours, so that sum is not comparable between tables and it is a control only. No requests. |
| `rating_agreement` | `chosen_by_rating_agreement/…` | Run `run_task --ablations rating_agreement` first. [Rating-agreement choice](format-choice.md#rating-agreement): one format per trial. |
| `equal_prior` | `equal_prior/<row>` | States, scores and likelihoods unchanged, uniform priors. No requests. |
| `no_behaviour_as_prior` | `no_behaviour_as_prior/<row>` | Readings that the main likelihood judged not to show the behaviour (`joint_percent`'s `shows_behaviour` false) get equal likelihoods, so their posterior is the prior, instead of being left out. Shows how much leaving them out helps. No requests. |
| `state_scores_by_probability` | `state_scores_by_probability/<row>` | The state scores' control: one option question per state and question (instruction text, state, question; high and low end labels, both orders), score = min + (max − min) × P(high end). States × questions × 2 requests per task. No rows when an answer is missing. |
| `fitted_gamma` | every row again as `<row>_fitted_gamma`; `sharpness.json` | γ ∈ {1, 2, 4, 8, 16}: each trial takes the γ that fits all other trials best (per question 1 − mean absolute error ÷ scale span, probabilities for distribution questions; ties go to the smaller γ). No requests. Choosing γ by r instead is a to-do. |
| `yes_no`, `joint_percent_thinking`, `verbal_levels` (and `joint_percent` when another likelihood is the main one) | `<likelihood>/<row>` | Likelihood ablations: any method other than the main one recomputes every row with it, the other components unchanged. `yes_no` takes 2 requests per state and reading; `joint_percent_thinking` one thinking request per reading (budget 3,000); `verbal_levels` is the original version's method: one thinking request per reading (budget 3,000) with all states listed, each given one of five named levels (very unlikely 0.05 … very likely 0.95). |
| `rule_check` | every row again as `rule_check_by_count_eps_<ε>/<row>` and `rule_check_by_share_eps_<ε>/<row>` | [Rule check](rule-check.md), component 2. Its rules are written from the trial's environment: one key-step thinking request per reading (budget 3,000) first, and the environment before the agent acts (`situation.environment`) from each trial's first reading with valid key steps. |
| `picture_agreement`, `whole_reading_match`, the four predictive checks, `behaviour_explanation` | every row again as `<weighting>/<row>` | See [reading weights](reading-weights.md). The whole-reading match is the plan's "reading weights: the VLM checks itself" control. These checks no longer depend on an environment; every trial is checked. |
