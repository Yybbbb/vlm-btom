# From behaviour to a rating

`run_task` writes the readings; `infer_mental_states` runs components 4–8 on them. Use the same model for both runs and replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

Inference reads `ratings.json` and `representation/` of the `run_task` run and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings. It uses every trial of the task; `baker2` lists no moves and has no inference.

## Components 4–8 {#per-trial}

States and priors come per trial from the situation before the agent acts; the likelihood is read from option log-probabilities of the agent's key steps.

!!! warning "Hindsight in the environment and the situation"
    Both texts keep a reading's entries by kind, not by the time they describe, so they can show where an agent ended up or the move being scored (Environment and 6b rows). The likelihood (6c) can then be read with the scored move in view, and states and priors (4–5) with the outcome in view.

| Component | Input and computation |
| --- | --- |
| 6a · Key steps | One text-only thinking request per reading (budget 3,000, one correction): instruction text (pictures not shown), the reading, the task's moves and the picture numbering. Reply: at most three steps, each the picture in which the move first shows, the move made and the other moves possible then, all from the task's list; and `reveals_action`, the objects and entries whose cue, definition or value shows a move or what it changed. A single-picture task has one step, in picture 0. Names must exist in the format. |
| Environment | From the trial's first reading with a valid key-step reply, in the order everything, predicates, scene_graph, positions, grid; the source is saved. Kept by kind, not by the time an entry describes: object names, the frame's geometry (no description), and the name, kind and value of these entries without an actor: each entry recorded per picture, at the first picture only (with several pictures, a collection with one item per picture counts as recorded per picture); each single position or segment; each collection of positions or segments (a layout such as walls). Every other entry is left out: single numbers, Booleans and enums, collections of other items, and entries with an actor. Facts from before the action that are not positions or segments (e.g. which truck is in which spot) are left out with them, a loss by design, not a leak. No recognition cues and no entry definitions, which the format's author wrote after seeing the whole trial. Every object and entry in that reading's `reveals_action` is left out, whatever its kind. Known open gap, not fixed: a kept entry can carry hindsight. A position or segment without an actor can be where an agent ended up or its path (`wu1` `blue_final_cell`; `aboody1` `arrow_segment`, the drawn arrow), an entry recorded as changes between pictures can already hold the first change at the first picture (6b row), and the only guard is `reveals_action`, which the VLM writes and can miss. The text's opening line, "These entries describe the ‹stimulus› before ‹agent› acts", is therefore not guaranteed. |
| 4–5 · States and priors | One thinking request per trial (budget 8,000, up to three attempts): instruction text (pictures not shown), the question picture, the environment, the questions with their scales. 2–10 mutually exclusive joint states, each with a positive prior and an answer per question; priors normalized. All readings and formats of the trial share the list. |
| 6b · Situation before a step | As the environment, but each entry recorded per picture gives the pictures before the step, entries with an actor included; no other entry with an actor is shown. Every object and entry in the reading's `reveals_action` is left out. A single-picture task uses the environment of that reading. The environment's open gap applies here too; kept positions and segments are shown whole, not cut at the step. An entry recorded as changes between pictures is cut at the step but can still hold the change that shows the scored move (`wu1` `box_move` defined as the change from frame i to frame i + 1). |
| 6c · Likelihood | One text-only option question per state × key step × reading: instruction text (pictures not shown), situation, "Assume this is true: ‹state›", "Which of these is the next move of ‹agent›?" and the possible moves in the task's order. Thinking off, one token, two cyclic orders averaged. P(a ∣ m, z) = product over the key steps of the probability of the move made. The service returns the five most likely tokens. A missing alternative's letter takes the fifth-best returned probability, its upper bound, and is recorded as `bounded_alternatives`; the reading is kept. If the letter of the move made is missing in either order, or a request fails in transport, the reading has no likelihood. |
| 7 · Posterior | Per reading, prior × P(a ∣ m, z), normalized. A format's readings are mixed with equal weight. |
| 0 · Value | V(R) = log P(a ∣ R) − λ · C(R). P(a ∣ R) is the mean over the format's readings of Σₘ P(m) P(a ∣ m, z) at γ = 1; C(R) is the format's number of entries. λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}; every λ is reported. Open point of component 6: P(a ∣ R) multiplies probabilities over key steps that the VLM picks separately for each reading, so V(R) can favour formats whose readings name fewer steps or fewer alternatives, whatever their quality. |
| 8 · Answers | For each λ, the formats' posteriors weighted by exp(V(R)), renormalized over the available formats, or the posterior of the format with the highest V(R). Each question's predicted rating is its expected scale answer under that posterior. Distribution questions: subtract the scale minima and divide by the group sum. Food-truck desires stay on 1–7 and its three beliefs sum to one. |

| Task | Agent | Observed action in the pictures | Moves offered at a step (from the instructions) | Key steps |
| --- | --- | --- | --- | --- |
| `wu1`, `wu2` | the blue player | Blue's cell, and any box it moves, from frame to frame | move up, down, left or right; stay in place; pick up the box; push or pull a box up, down, left or right; let go of the box | up to 3 |
| `aboody1` | Sarah | The arrow to the field she chose | search the field on the left; search the field on the right | 1, in picture 0 |
| `aboody2` | the pirates | The drawn route: by way of the map or straight to the beach | sail to the map on the green square, then to the beach; sail straight to the beach without the map | 1, in picture 0 |
| `baker1` | Harold | The student's cell from frame to frame, and his meal | walk up, down, left or right; stay in place; eat at the truck in this spot | up to 3 |

| Row (`…/bayesian_per_trial_key_steps`) | Interpretation |
| --- | --- |
| `value_weighted_lambda_<λ>` | The model: available formats weighted by exp(V(R)), renormalized. |
| `best_by_value_lambda_<λ>` | The model: the format with the highest V(R); ties go to fewer entries, then the name. |
| `<format>` | One format's posterior. |
| `<weighting>/<row>` | Ablations only: a row above with other reading weights ([Reading weights](reading-weights.md#rows)). |

Each missing piece is counted in `diagnostics.json` and left empty: `no_environment` (no reading with valid key steps), `invalid_states`, `invalid_key_steps`, `no_key_steps` (the reading shows no move), `zero_likelihood`, `uncovered_move` (the move made missing from the top log-probabilities), `transport_failure` and `missing_step_answers`; the rule check adds `no_rules` and `invalid_rule_check` ([Reading weights](reading-weights.md#rule-check)). `bounded_alternatives` records each answer whose missing alternatives were bounded. A trial without states has no prediction; a reading without a likelihood loses its weight within its format. `mental_states/summary.md` gives n (finite trial–question pairs), Pearson r, mean absolute error and trials without predictions for each row, per question and per headline scope; the `constant` row is shown as Random (constant), the proposal's floor ([Scoring](scoring.md)). Wu also reports r within red’s failures and successes, classified from the final reference position after prediction.

## Ablations {#ablations}

Each ablation is off by default and turned on by name with `--ablations`. Equal mixing and the rating-agreement choice replace component 0's value score with another way to combine or choose the formats; the rule check and behaviour weighting replace the equal reading weights ([Reading weights](reading-weights.md)). Their rows sit beside the model's.

| `--ablations` | Commands | Rows added (`…/bayesian_per_trial_key_steps`) | Rule |
| --- | --- | --- | --- |
| `equal_mixing` | `infer_mental_states` | `all_formats_mixed` | Each of the F formats with a posterior on the trial contributes 1/F. A trial without one has no prediction. |
| `rating_agreement` | `run_task`, then `infer_mental_states` | `chosen_by_rating_agreement` | [Rating-agreement choice](format-choice.md#rating-agreement): one format per trial, picked from forced-choice ratings of its readings; the row is that format's posterior. A trial with no chosen format, or whose chosen format has no posterior, has no prediction. |
| `rule_check` | `infer_mental_states` | `rule_check_by_count_eps_<ε>/<row>` and `rule_check_by_share_eps_<ε>/<row>`, ε ∈ {0.5, 0.1, 0.01}, for every row of the model | [Rule check](reading-weights.md#rule-check), component 2: one thinking request per trial writes its rules, one per reading answers each rule "yes" or "no" for every step (or the one picture); weight ε^v by count or ε^(v/n) by share, v of n answers "no". A reading without answers gets no weight. 1 + number of readings requests per trial. |
| `behaviour_explanation` | `infer_mental_states` | `behaviour_explanation/<row>` for every row of the model | [Weights](reading-weights.md#weights) w ∝ P(a ∣ z), the reading's marginal likelihood at γ = 1; no request. |
| `fitted_gamma` | `infer_mental_states` | `<row>_fitted_sharpness` for every row | Per reading, prior × (P(a ∣ m, z) ÷ its largest value)^γ, normalized. For each predicted trial, γ ∈ {1, 2, 4, 8, 16} with the best mean fit on the other trials: per question, 1 − mean absolute error ÷ scale span (probabilities for a distribution). Ties take the smaller γ. The value weights keep γ = 1. `sharpness.json` lists each row's γ by trial. |
