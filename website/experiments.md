# Running experiments

## Convert the datasets

Install the [dependencies](setup.md) before converting the participant materials.

```bash
uv run --no-sync python -m vlmbtom.commands.build_aboody_tasks
uv run --no-sync python -m vlmbtom.commands.build_baker_tasks
```

The converted files hold the instruction text and pictures of the egg hunt, the pirates and the food trucks, and each food-truck trial's questions, as the requests send them; Wu reads its sources directly. Convert again whenever the builders change.

[Tasks and data](code/tasks.md)

## First run

After conversion, run the following in order with one model. Every command uses all trials of each task and writes to `outputs/models/<model>/<task>/`. `run_task` sends the VLM-alone baseline, the format proposals and the readings; `infer_mental_states` runs components 4–8 on them.

```sh
set -e
cmd() { module=$1; shift; uv run --no-sync python -m "vlmbtom.commands.$module" "$@"; }
for task in wu1 wu2 aboody1 aboody2 baker1; do
  cmd run_task "$task" --send-baseline-requests
  cmd infer_mental_states "$task"
done
```

[Ablations](code/bayesian-inference.md#ablations) are off by default. To add them, pass `--ablations rating_agreement` to `run_task` and `--ablations value_score rating_agreement equal_prior no_behaviour_as_prior state_scores_by_probability yes_no joint_percent_thinking verbal_levels fitted_gamma rule_check picture_agreement whole_reading_match structured_predictive_check_per_step structured_predictive_check_rolled_forward free_text_predictive_check_per_step free_text_predictive_check_rolled_forward behaviour_explanation` (any of them) to `infer_mental_states`; `state_scores_by_probability` sends states × questions × 2 requests per task, `yes_no` two requests per state and reading, `joint_percent_thinking` and `verbal_levels` one thinking request per reading (`--likelihood <method>` makes another method the main model's likelihood, written to `mental_states_<method>/`), `fitted_gamma` none; per trial, `rule_check` sends one key-step thinking request per reading plus 1 + number of readings thinking requests, `picture_agreement` one thinking request per reading, `whole_reading_match` two requests per reading (one option question in two orders), `structured_predictive_check_per_step` and `free_text_predictive_check_per_step` each two thinking requests per step and reading and `structured_predictive_check_rolled_forward` and `free_text_predictive_check_rolled_forward` each two per reading (prediction and comparison; not for the egg hunt and pirates, which refuse them), the others none. With `rule_check` on, rows combining it with each component 3 check that is on are added, without requests ([combinations](code/reading-weights.md#combinations)). The per-step checks are meant for a smaller run with `--trials` ([requests per trial](code/predictive-check.md#per-trial)). The main model uses γ = 1; `fitted_gamma` adds every row with γ fitted leave-one-trial-out over all trials.

The fixed scene readers are a separate command and the model does not use them: `cmd read_scenes "$task"` for `wu1`, `wu2`, `aboody1`, `aboody2`, `baker1` or `baker2`.

For a pilot, give both commands the same `--trials ID ...`; inference then reads what `run_task` wrote for those trials.

## Saved runs



| In the shared folder | In your checkout |
| --- | --- |
| `README.md` | Describes the shared folder |
| `models/<model>/<task>/` | `outputs/models/<model>/<task>/` |
| `cache/vlm_replies.sqlite` | `.cache/vlm_replies.sqlite` |

With the reply cache in place, the commands below repeat a run without sending requests.

## Cache-only replay

Use the matching task data and a reply database containing all requests for the selected model and options, including both frame-baseline orders. Every request carries the client's sampling settings, so replies stored under other settings are not reused.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task aboody2 --cache-only
uv run --no-sync python -m vlmbtom.commands.infer_mental_states aboody2 --cache-only
```

## Output files

Converted tasks live in `outputs/tasks/<task>/`. Paths below are relative to `outputs/models/<model>/<task>/`. `run_task` with `--trials` places all artifacts under `subsets/<selection hash>/`; inference with `--trials` reads that subset and writes under its destination directory.

### Fixed scene readers: Aboody and Baker

| Path | Contents |
| --- | --- |
| `reading/<reader>/<id>.json` | Selected scene and evidence. Hall keeps refinement evidence and omits initial candidates. A null scene records the rejection in `failure`. The pirate record includes the grid. |
| `reading/accuracy/<reader>.json` | Per-trial comparisons with reference scenes or independent pixel measurements. |
| `reading/diagnostics.json` | Reader token totals, retry count, missing option names and `rejected_readings`, the trials whose reading the reader or the task's rules rejected, with the reason. |

### Fixed scene readers: Wu

| Path | Contents |
| --- | --- |
| `reading/episodes.json`, `reading/summary.json` | Episodes hold selected geometry and per-frame display readings. Inspect `failures` and `no_scene_reason` for rejected candidates. The summary counts completed trials and failures. |
| `reading/reading_log.jsonl` | Request events contain parameters, reply, cache status and elapsed time. Option-score events report `option_mass` and `covered` after their requests. Selection and failure events identify decisions and reasons. |

### Wu pixel checker

| Path | Contents |
| --- | --- |
| `pixel_check.json`, `authored_pixel_check.json` | Pixel agreement counts and per-field disagreements. The authored comparison applies to `wu1`. |

### Direct task runner

| Path | Contents |
| --- | --- |
| `texts.json` | Instructions, queries, optional groups, Wu’s displayed wording and each food-truck trial's own questions (`trial_questions`), which the baseline asks. |
| `representation/format_choice.json` | Readings per form, trial IDs, accepted formats and proposal attempts. |
| `representation/format_choice/<form>.json`, `representation/format_choice_quality.json` | Trial-aligned readings with seed, faults, record and text by form (with the rating-agreement ablation, also each reading's rating), plus aggregate quality and coverage. |
| `representation/format_choice_rating_agreement.json` | Rating-agreement ablation only. Per trial: each format's mean rating, the reference and its source, usefulness, cost and value per format, and the chosen format. |
| `ratings.json`, `diagnostics.json`, `summary.md` | Trial IDs and the VLM-alone series `frames/forced_choice`, failures and main-client usage, and its scores. Scalar answers use participant scales and distribution answers are probabilities. |

### Mental-state inference

| Path | Contents |
| --- | --- |
| `mental_states/states.json` | Per trial: its environment, the reading it came from, the names left out of it, and its states with priors and answers. |
| `mental_states/likelihoods.json` | Per format and trial: each reading's likelihood per state (with `joint_percent` also its behaviour, alternatives, state order and faults) and posterior, and the format's posterior and P(a ∣ R). `mental_states/states.json`: the task's variables, levels, priors, state scores and order checks (a copy of `task_states.json`). |
| `mental_states/value.json` | Per trial and format: P(a ∣ R), entry count C(R), and for each λ the value V(R), the renormalized exp(V(R)) and the best format. |
| `mental_states/{ratings,coverage,diagnostics}.json` | Predictions in trial order (`frames/forced_choice` copied from `run_task`), unavailable formats by trial, and failure details. |
| `mental_states/sharpness.json` | With `fitted_gamma` only: each `…_fitted_gamma` row's γ in trial order. |
| `mental_states/rule_check.json` | `rule_check` ablation only. Per trial: its rules, and per format each reading's yes/no answers with v ("no") and n, or the reason it has none. |
| `mental_states/picture_agreement.json` | `picture_agreement` ablation only. Per trial and format: each reading's claims and yes/no answers with v ("no") and n, or the reason it has none. |
| `mental_states/whole_reading_match.json` | `whole_reading_match` ablation only. Per trial and format: each reading's P(Yes), or the reason it has none. |
| `mental_states/structured_predictive_check_{per_step,rolled_forward}.json` | Structured predictive-check ablations only, one file each. Per trial and format: each reading's predictions, claims and yes/no answers (per step: for each step) with v ("no") and n, or the reason it has none. |
| `mental_states/free_text_predictive_check_{per_step,rolled_forward}.json` | Free-text predictive-check ablations only, one file each. Per trial and format: each reading's descriptions and yes/no answers (per step: for each step) with v ("no") and n, or the reason it has none. |
| `mental_states/reading_weights.json` | Reading-weight ablations only (`rule_check`, `picture_agreement`, `whole_reading_match`, `structured_predictive_check_per_step`, `structured_predictive_check_rolled_forward`, `free_text_predictive_check_per_step`, `free_text_predictive_check_rolled_forward`, `behaviour_explanation`), and the rule check's combinations. Per weighting: each reading's renormalized weight by format and trial, and the value choices as in `value.json`. |
| `mental_states/summary.md`, `mental_states/summary.json` | Point estimates, finite trial–question counts, missing predictions and Wu outcome strata. |

### Scoring for either runner

| Path | Contents |
| --- | --- |
| `references.json` | Aligned trial IDs, question tags, participant means and the `constant` row, the proposal's floor, which summaries label Random (constant). Files go beside the ratings being scored. |
| `metrics.json` | Pearson r and MAE with trial-bootstrap intervals by question and group, and pooled only when every question shares one scale. |
| `split_half.json` | Participant split-half agreement, its interval, MAE and corrected reliability. |

Reader crops and annotations live in `reading/pictures/<id>/`. Validity-only `run_task` runs write the proposals, readings, quality and a summary of trials without a valid reading per format, and skip the baseline, references, metrics and split-half. A missing answer is null in `ratings.json` under the same series name everywhere. Distribution predictions are probabilities.

## Command reference

Run each module with `uv run --no-sync python -m vlmbtom.commands.<command>`. All commands accept `-h/--help`. Flags default to off. Task arguments are required.

| Command | Options and defaults |
| --- | --- |
| `check_api` | No task or options beyond help. |
| `build_aboody_tasks` | Default converts both experiments. `--check-pictures` checks every converted egg picture against its scene instead. |
| `build_baker_tasks` | Builds both tasks. Internal `--read-mat` starts the conversion worker with the data-build group. |
| `read_scenes TASK` | Fixed scene readers, separate from the model. `wu1`, `wu2`, `aboody1`, `aboody2`, `baker1`, `baker2`. `--cache-only` reuses replies. |
| `run_task TASK` | `--cache-only` requires cached replies. `--send-baseline-requests` allows fresh VLM-alone requests unless replaying. `--trials ID ...` selects known trial IDs (default all trials). `--validity-only` requires `--trials` and runs only proposals and readings. `--ablations rating_agreement` also rates the readings and saves the rating-agreement choice. |
| `infer_mental_states TASK` | Not for `baker2`. `--candidates` takes one or more of positions, grid, scene_graph, predicates, everything (default all). `--ablations` takes one or more of value_score, rating_agreement, equal_prior, no_behaviour_as_prior, state_scores_by_probability, fitted_gamma, yes_no, joint_percent, joint_percent_thinking, verbal_levels, rule_check, picture_agreement, whole_reading_match, structured_predictive_check_per_step, structured_predictive_check_rolled_forward, free_text_predictive_check_per_step, free_text_predictive_check_rolled_forward, behaviour_explanation (default none; the four predictive checks are refused for `aboody1` and `aboody2`). `--likelihood` picks the main model's likelihood (default joint_percent; another one writes to `mental_states_<method>`). `--cache-only` requires cached replies. `--trials ID ...` selects known trial IDs and reads the matching `run_task --trials` subset. `--output-dir` defaults to `mental_states` under the run. `--ratings-file` defaults to the run's `ratings.json`. |

`run_task` accepts all six task IDs.
