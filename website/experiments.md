# Running experiments

## Convert the datasets

Install the [dependencies](setup.md) before converting the participant materials.

```bash
uv run --no-sync python -m vlmbtom.commands.build_aboody_tasks
uv run --no-sync python -m vlmbtom.commands.build_baker_tasks
```

[Development split and held-out access](code/tasks.md)

## First run

After conversion, run the following in order with one model. Set `designs=format_choice` for the model alone or `designs=format_choice,quantity_code` for both. Complete Wu 1 before Wu 2.

```sh
set -e
designs=format_choice
cmd() { module=$1; shift; uv run --no-sync python -m "vlmbtom.commands.$module" "$@"; }
for task in aboody1 aboody2 baker1; do
  cmd read_scenes "$task"
  cmd run_task "$task" --designs "$designs" --send-baseline-requests
  cmd infer_mental_states "$task"
done
for task in wu1 wu2; do
  cmd run_task "$task" --designs "$designs" --send-baseline-requests
  cmd infer_mental_states "$task"
done
```

For held-out scoring, finish matching development direct scoring and inference first. Retain all development outputs and the SQLite cache of state proposals. Allow fresh frame requests on the held-out direct run when its frame cache is empty.

For `aboody1`, `aboody2` and `baker1`, pass `--heldout` to `read_scenes`, `run_task` and `infer_mental_states`, in order, to select only held-out trials. Development is the default. Results go under `outputs/models/<model>/<task>/heldout/`. Each scoring appends to `outputs/heldout_runs.jsonl`. Fit-selected formats use the same model and task’s saved development choice. Each fitted γ uses all development trials. The summary identifies unavailable fitted rows. Value selection uses each trial’s predictions.

| Step | Held-out command (same shell, model and designs as development) |
| --- | --- |
| 1 | `for task in aboody1 aboody2 baker1; do cmd read_scenes "$task" --heldout; done` |
| 2 | `for task in aboody1 aboody2 baker1; do cmd run_task "$task" --heldout --designs "$designs" --send-baseline-requests; done` |
| 3 | `for task in aboody1 aboody2 baker1; do cmd infer_mental_states "$task" --heldout; done` |

## Saved runs



| In the shared folder | In your checkout |
| --- | --- |
| `README.md` | Describes the shared folder |
| `models/<model>/<task>/` | `outputs/models/<model>/<task>/` |
| `heldout_runs.jsonl` | `outputs/heldout_runs.jsonl` |
| `cache/vlm_replies.sqlite` | `.cache/vlm_replies.sqlite` |

With the reply cache in place, the commands below repeat a run without sending requests.

## Cache-only replay

Use the matching task data, saved reader records and a reply database containing all requests for the selected model and options, including both frame-baseline orders when frames are selected.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task aboody2 --scenes reader --designs format_choice --cache-only
uv run --no-sync python -m vlmbtom.commands.infer_mental_states aboody2 --cache-only
```

## Output files

Converted tasks live in `outputs/tasks/<task>/`. Paths below are relative to `outputs/models/<model>/<task>/` for reader runs. Truth runs use `truth_scenes/`. Direct runs with `--trials` place all artifacts under `subsets/<selection hash>/`. Inference reads the full-run inputs and writes subsets under its destination directory.

### Aboody and Baker reader

| Path | Contents |
| --- | --- |
| `reading/<reader>/<id>.json` | Selected scene and evidence. Hall keeps refinement evidence and omits initial candidates. A null scene records the rejection in `failure`. The pirate record includes the grid. |
| `reading/accuracy/<reader>.json` | Per-trial comparisons with reference scenes or independent pixel measurements. |
| `reading/diagnostics.json` | Reader token totals, retry count and missing option names. |

### Wu frame reader

| Path | Contents |
| --- | --- |
| `reading/episodes.json`, `reading/summary.json` | Episodes hold selected geometry and per-frame display readings. Inspect `failures` and `no_scene_reason` for rejected candidates. The summary counts completed trials and failures. |
| `reading/reading_log.jsonl` | Request events contain parameters, reply, cache status and elapsed time. Option-score events report `option_mass` and `covered` after their requests. Selection and failure events identify decisions and reasons. |

### Wu pixel checker

| Path | Contents |
| --- | --- |
| `pixel_check.json`, `authored_pixel_check.json` | Pixel agreement counts and per-field disagreements. The authored comparison applies to `wu1`. |

### Quantity-code comparison

| Path | Contents |
| --- | --- |
| `representation/quantity_code.json` | Proposal bank and trial rows with `id`, `scene` and per-candidate `text`, `data` and `entries`. |

### Direct task runner

| Path | Contents |
| --- | --- |
| `texts.json` | Instructions, queries, optional groups and Wu’s displayed wording. |
| `representation/format_choice.json` | Readings per form, trial IDs, accepted candidate schemas and proposal attempts. |
| `representation/format_choice/<form>.json`, `representation/format_choice_quality.json` | Trial-aligned reading samples, faults, text and ratings by form, plus aggregate quality and coverage. |
| `representation/choice.json` | Combined and format-only runs write this file. It records fit winners and trial choices when fitted. Held-out repeats the development winner. Format choice also records per-trial value selections. A single-design run writes its own `designs/<design>/choice.json`. |
| `ratings.json`, `diagnostics.json`, `summary.md` | Trial IDs and prediction series, failures and main-client usage, and a summary of comparisons. Single-design runs write these under `designs/<design>/`. The note is generic. Scalar answers use participant scales and distribution answers are probabilities. |

### Mental-state inference

| Path | Contents |
| --- | --- |
| `mental_states/{states,likelihoods,choices,sharpness}.json` | State proposals and priors, reading likelihoods and posteriors, chosen formats and fitted sharpness. |
| `mental_states/{ratings,direct_thinking,coverage,diagnostics}.json` | Predictions in trial order, individual thinking answers or errors, unavailable formats and failure details. |
| `mental_states/summary.md`, `mental_states/summary.json` | Point estimates, finite trial–question counts on development and the whole split size on held-out runs, missing predictions and Wu outcome strata. |

### Scoring for either runner

| Path | Contents |
| --- | --- |
| `references.json` | Aligned trial IDs, question tags, participant means and the constant and available Wu designed-label reference. Files go beside the ratings being scored. |
| `metrics.json` | Pearson r and MAE with trial-bootstrap intervals by question, group and pooled scope, plus explicitly selected paired differences. |
| `split_half.json` | Participant split-half agreement, its interval, MAE and corrected reliability. |

Reader crops and annotations live in `reading/pictures/<id>/`. Named direct subsets still read full Aboody/Baker reader files. Single-design runs share readings, texts and quality. Every enabled design publishes its choice and matching ratings path in `representation/choices/<design>.json`. Quantity-only writes its scored choice under `designs/quantity_code/`. Validity-only writes coverage, ratings and midpoint counts and skips references, metrics and split-half. Quantity means omit unusable predictions. Distribution predictions are probabilities. Inference always reads full reader inputs, including for a subset or custom output. When a held-out override excludes frames, the direct summary can label its first remaining series as the frame baseline. Use the series keys in ratings.json for identification. The mixed direct-thinking ratings are under `format_choice/all_formats_mixed/direct_thinking`.

## Command reference

Run each module with `uv run --no-sync python -m vlmbtom.commands.<command>`. All commands accept `-h/--help`. Flags default to off. Task arguments are required.

| Command | Options and defaults |
| --- | --- |
| `check_api` | No task or options beyond help. |
| `build_aboody_tasks` | Default converts both experiments. `--check-pictures dev / all` checks converted egg pictures instead. |
| `build_baker_tasks` | Builds both tasks. Internal `--read-mat` starts the conversion worker with the data-build group. |
| `read_scenes TASK` | Aboody/Baker only. `--cache-only` reuses replies. `--heldout` selects the held-out split. |
| `run_task TASK` | `--scenes reader` (default) or `truth`. `--designs format_choice,quantity_code` (both by default) or either name. `--cache-only` requires cached replies. `--send-baseline-requests` allows fresh frame ratings unless replaying. `--trials ID ...` selects known development IDs (default full split). `--validity-only` requires explicit trials and only format_choice. `--heldout` refuses both subset options. |
| `run_task --tool-pairs` | Default forced choice on frames, scene_text and candidate texts. Use comma-separated signed input:tool overrides such as `--tool-pairs=-frames:forced_choice,+frames+quantity_code:forced_choice`. Names include quantity_code/seed-0 through seed-4 and the chosen design alias. The only combined input is frames+quantity_code. Format reading and rating run whenever format_choice is enabled. |
| `infer_mental_states TASK` | `--methods` takes one or more of poles, proposed (default both). `--candidates` takes one or more of positions, grid, scene_graph, predicates, everything (default all). `--proposed-candidates` overrides that list only for proposed. `--cache-only` requires cached replies. `--trials ID ...` selects known development IDs. `--output-dir` defaults to mental_states under the reader run. `--ratings-file` defaults to the frame ratings named by the format choice file. `--heldout` refuses trials, output-dir and ratings-file. |

Held-out mode is supported for aboody1, aboody2 and baker1. Other tasks reject it. Both scoring commands accept all six task IDs on development.
