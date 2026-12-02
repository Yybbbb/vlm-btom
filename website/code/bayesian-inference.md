# From behaviour to a rating

`run_task` writes the readings; `infer_mental_states` runs components 4–8 on them. Use the same model for both runs and replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

Inference reads `ratings.json` and `representation/` of the `run_task` run and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings. It uses every trial of the task; `baker2` lists no moves and has no inference.

## Components 4–8 {#per-trial}

States and priors come per trial from the situation before the agent acts; the likelihood is read from option log-probabilities of the agent's key steps.

| Component | Input and computation |
| --- | --- |
| 6a · Key steps | One text-only thinking request per reading (budget 3,000, one correction): instruction text (pictures not shown), the reading, the task's moves and the picture numbering. Reply: at most three steps, each the picture in which the move first shows, the move made and the other moves possible then, all from the task's list; and `reveals_action`, the objects and entries whose cue, definition or value shows a move or what it changed. A single-picture task has one step, in picture 0. Names must exist in the format. |
| Environment | From the trial's first reading with a valid key-step reply, in the order everything, predicates, scene_graph, positions, grid; the source is saved. Only what existed before the agent acted: object names, the frame's geometry (no description), and the name, kind and value of each entry without an actor, per-picture entries at the first picture only. No recognition cues and no entry definitions, which the format's author wrote after seeing the whole trial. Every object and entry in that reading's `reveals_action` is left out, whatever its kind. With several pictures, a collection with one item per picture counts as recorded per picture; any other collection is kept only if it holds positions or segments (a layout such as walls), since states, counts or labels collected over the animation cannot be placed in time. |
| 4–5 · States and priors | One thinking request per trial (budget 8,000, up to three attempts): instruction text (pictures not shown), the question picture, the environment, the questions with their scales. 2–10 mutually exclusive joint states, each with a positive prior and an answer per question; priors normalized. All readings and formats of the trial share the list. |
| 6b · Situation before a step | As the environment, but each per-picture entry gives the pictures before the step (the agent's own entries included). Every object and entry in the reading's `reveals_action` is left out. A single-picture task uses the environment of that reading. |
| 6c · Likelihood | One text-only option question per state × key step × reading: instruction text (pictures not shown), situation, "Assume this is true: ‹state›", "Which of these is the next move of ‹agent›?" and the possible moves in the task's order. Thinking off, one token, two cyclic orders averaged. P(a ∣ m, z) = product over the key steps of the probability of the move made. The service returns the five most likely tokens. A missing alternative's letter takes the fifth-best returned probability, its upper bound, and is recorded as `bounded_alternatives`; the reading is kept. If the letter of the move made is missing in either order, or a request fails in transport, the reading has no likelihood. |
| 7 · Posterior | Per reading, prior × P(a ∣ m, z), normalized. A format's readings are mixed with equal weight. |
| 0 · Value | V(R) = log P(a ∣ R) − λ · C(R). P(a ∣ R) is the mean over the format's readings of Σₘ P(m) P(a ∣ m, z) at γ = 1; C(R) is the format's number of entries. λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}; every λ is reported. |
| 8 · Answers | For each λ, the formats' posteriors weighted by exp(V(R)), renormalized over the available formats, or the posterior of the format with the highest V(R). Each question's predicted rating is its expected scale answer under that posterior. Distribution questions: subtract the scale minima and divide by the group sum. Food-truck desires stay on 1–7 and its three beliefs sum to one. |

| Task | Agent | Observed action in the pictures | Moves offered at a step (from the instructions) | Key steps |
| --- | --- | --- | --- | --- |
| `wu1`, `wu2` | the blue player | Blue's cell, and any box it moves, from frame to frame | move up, down, left or right; stay in place; push or pull a box up, down, left or right | up to 3 |
| `aboody1` | Sarah | The arrow to the field she chose | search the field on the left; search the field on the right | 1, in picture 0 |
| `aboody2` | the pirates | The drawn route: by way of the map or straight to the beach | sail to the map on the green square, then to the beach; sail straight to the beach without the map | 1, in picture 0 |
| `baker1` | Harold | The student's cell from frame to frame, and his meal | walk up, down, left or right; stay in place; eat at the truck in this spot | up to 3 |

| Row (`…/bayesian_per_trial_key_steps`) | Interpretation |
| --- | --- |
| `value_weighted_lambda_<λ>` | The model: available formats weighted by exp(V(R)), renormalized. |
| `best_by_value_lambda_<λ>` | The model: the format with the highest V(R); ties go to fewer entries, then the name. |
| `<format>` | One format's posterior. |

Each missing piece is counted in `diagnostics.json` and left empty: `no_environment` (no reading with valid key steps), `invalid_states`, `invalid_key_steps`, `no_key_steps` (the reading shows no move), `zero_likelihood`, `uncovered_move` (the move made missing from the top log-probabilities), `transport_failure` and `missing_step_answers`. `bounded_alternatives` records each answer whose missing alternatives were bounded. A trial without states has no prediction; a reading without a likelihood loses its weight within its format. `mental_states/summary.md` gives n (finite trial–question pairs), Pearson r, mean absolute error and trials without predictions for each row, per question and per headline scope. Wu also reports r within red’s failures and successes, classified from the final reference position after prediction.

## Ablations {#ablations}

Each ablation is off by default and turned on by name with `--ablations`. Equal mixing and the rating-agreement choice replace component 0's value score with another way to combine or choose the formats; their rows sit beside the model's.

| `--ablations` | Commands | Rows added (`…/bayesian_per_trial_key_steps`) | Rule |
| --- | --- | --- | --- |
| `equal_mixing` | `infer_mental_states` | `all_formats_mixed` | Each of the F formats with a posterior on the trial contributes 1/F. A trial without one has no prediction. |
| `rating_agreement` | `run_task`, then `infer_mental_states` | `chosen_by_rating_agreement` | [Rating-agreement choice](format-choice.md#rating-agreement): one format per trial, picked from forced-choice ratings of its readings; the row is that format's posterior. A trial with no chosen format, or whose chosen format has no posterior, has no prediction. |
| `fitted_gamma` | `infer_mental_states` | `<row>_fitted_sharpness` for every row | Per reading, prior × (P(a ∣ m, z) ÷ its largest value)^γ, normalized. For each predicted trial, γ ∈ {1, 2, 4, 8, 16} with the best mean fit on the other trials: per question, 1 − mean absolute error ÷ scale span (probabilities for a distribution). Ties take the smaller γ. The value weights keep γ = 1. `sharpness.json` lists each row's γ by trial. |
