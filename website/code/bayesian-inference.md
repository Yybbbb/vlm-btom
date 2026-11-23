# From behaviour to a rating

Use the same model for both runs. After preparing the reader inputs, generate the format choices, ratings and readings, then run inference. Replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --scenes reader --designs format_choice --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

Inference reads `representation/choices/format_choice.json` and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings.

| Component | Input and computation |
| --- | --- |
| 4 · States | Each selected method receives the instructions, questions and scales. `poles` describes the agent at each endpoint of each question. `proposed` gives 2–10 mutually exclusive states, each with an answer on every scale. The thinking budget is 8,000 tokens, with up to three attempts to obtain valid JSON. |
| 5 · Prior | Each endpoint pair starts at ½, ½. Proposed states use the normalized positive weights in the reply. The equal-priors comparison assigns each of those same states 1/S and reuses all likelihoods. |
| 6 · Likelihood | The VLM judges the observed behaviour under each state for each reading. Very unlikely, unlikely, as likely as not, likely and very likely map to .05, .25, .50, .75 and .95. |
| 7 · Posterior | Within each reading, normalize prior × likelihood^γ across the states of each group. Average these posteriors within format using surviving positive reading weights (equal when unspecified). Average the available format posteriors equally. |
| 8 · Answers | Take each question’s expected scale answer under its mixed posterior. For distribution questions, subtract the scale minima and divide by the group sum after mixing. Food-truck desires remain on 1–7 and its three beliefs sum to one. |

| Likelihood | Request and output |
| --- | --- |
| `joint_thinking` | Trial instructions, reading and all state sentences. A 3,000-token thinking budget and a final level per state ID. For poles, the subsequent update is independent for each pair. |

| Row | Interpretation |
| --- | --- |
| `all_formats_mixed` | Each of F available formats contributes 1/F. An unassessable reading loses its weight within its format. A format with no surviving positive mass drops out. An empty mixture has no prediction. |
| `chosen_by_value` | Use the trial’s saved format choice in `representation/choices/format_choice.json`. If the chosen format cannot supply a prediction for this row, the trial is missing. |
| `forced_choice` | The frame row is the VLM-alone baseline. The text comparison uses the saved direct ratings of the same readings and the same weighting rule. The direct scorer expresses distribution answers as probabilities. |
| `direct_thinking` | One text-only request per reading receives trial instructions, the reading, and the displayed questions with their scales. It has the joint judge’s 3,000-token thinking budget. Mix valid numeric answers before converting distribution groups. |
| `_fitted_sharpness` | For each Bayesian row and left-out trial, choose γ from 1, 2, 4, 8, 16 by mean range-scaled fit on the other included development trials. Ties use the smaller γ. Held-out rows repeat the γ fitted on all development trials. The fixed row uses γ = 1. |

The joint likelihood and the direct-thinking comparison retry malformed final JSON once. The run records remaining failures per reading and unavailable formats per trial. `mental_states/summary.md` gives development n (finite trial–question pairs) or held-out n (all trials), Pearson r, mean absolute error and trials without predictions for each question and pooled. Wu also reports r within red’s failures and successes, classified from the final reference position after prediction.
