# Pipeline

## Flowcharts {#flowcharts}

Steps with a thick orange border send VLM requests, cylinders are saved files, the other steps are code only. After the readings, every request is text only: no pictures.

### Whole run

The default run of one task: `run_task <task> --designs format_choice`, then `infer_mental_states <task>`.

```mermaid
flowchart TB
  classDef vlm stroke:#e07b1f,stroke-width:3px
  classDef file stroke:#3a6fb0,stroke-width:2px

  src[("Source releases in data/external/")]:::file
  build["build_aboody_tasks · build_baker_tasks"]
  taskfile[("outputs/tasks/TASK/data.json")]:::file
  load["Task loader: trials, pictures, instructions,<br/>questions, participant ratings"]
  src -->|"Aboody, Baker"| build --> taskfile --> load
  src -->|"Wu, read directly"| load
  sr["Fixed scene reader: read_scenes (Aboody, Baker), inline for Wu"]:::vlm
  load --> sr

  subgraph RT["run_task"]
    direction TB
    alone["VLM alone: forced choice on the pictures<br/>frames/forced_choice"]:::vlm
    scene["Forced choice on the fixed reader's scene<br/>scene_text/forced_choice"]:::vlm
    prop["0 · Five formats proposed per trial"]:::vlm
    readings["1–3 · Three readings per format, checked, rendered as text"]:::vlm
    rate["Forced choice on each reading text,<br/>mean per format"]:::vlm
    value["chosen_by_value: one format per trial,<br/>agreement with everything minus entry cost"]
    fit["chosen_by_fit: one format for all trials by development fit,<br/>read once more with thinking"]:::vlm
    prop --> readings --> rate
    rate --> value
    rate --> fit
  end
  load --> alone
  load --> prop
  sr --> scene

  rtout[("representation/format_choice/FORMAT.json<br/>representation/choices/format_choice.json<br/>ratings.json · summary.md")]:::file
  value --> rtout
  fit --> rtout
  alone --> rtout
  scene --> rtout

  subgraph IM["infer_mental_states"]
    direction TB
    saved["Surviving readings per format, equal weights;<br/>per-trial value choice; VLM-alone ratings"]
    states["4–5 · States and priors, once per task: poles, proposed"]:::vlm
    like["6 · Likelihood: one thinking request per reading"]:::vlm
    bayes["7 · Posterior per reading, mixed over the format's readings"]
    resp["8 · Formats mixed with equal mass → expected answers"]
    gam["γ = 1 and γ fitted on the other development trials"]
    direct["direct_thinking: numeric answers with thinking per reading"]:::vlm
    fcmix["Forced-choice ratings of the readings, mixed the same way"]
    saved --> like
    states --> like --> bayes --> resp --> gam
    saved --> direct
    saved --> fcmix
  end
  rtout --> saved

  score["Scoring against participants' mean ratings:<br/>r and mean absolute error per question and pooled"]
  gam --> score
  direct --> score
  fcmix --> score
  imout[("mental_states/states.json · likelihoods.json<br/>ratings.json · summary.md")]:::file
  score --> imout
```

`wu2` runs no fit of its own: `chosen_by_fit` takes the format chosen on `wu1`.

### One trial, components 0–8

The rows `bayesian_poles_joint_thinking` and `bayesian_proposed_joint_thinking` of `format_choice/all_formats_mixed`.

```mermaid
flowchart TB
  classDef vlm stroke:#e07b1f,stroke-width:3px

  pics["Trial pictures"]
  task["Task instructions and questions"]
  task --> c0
  pics --> c0
  pics --> c1

  subgraph PER["For each of the five formats: positions, grid, scene_graph, predicates, everything"]
    direction TB
    c0["0 · Schema proposed from pictures and questions, with thinking<br/>objects, entries, shared frame; at most 12 entries (30 for everything),<br/>6 of them computed; answer vocabulary removed; up to 3 attempts"]:::vlm
    c1["1 · Three readings fill the schema from the pictures<br/>temperature 0.7, seeds 0–2"]:::vlm
    c2["2 · Structural checks: types, shapes, coordinate bounds;<br/>one corrected retry; computed entries run in a restricted executor"]
    c3["3 · Surviving readings rendered as text, equal weights"]
    c6["6 · Likelihood: per reading, one thinking request judges every state<br/>very unlikely … very likely = 0.05 … 0.95"]:::vlm
    c7["7 · Posterior per reading ∝ prior × (likelihood / largest)^γ,<br/>mixed over the format's readings"]
    c0 --> c1 --> c2 --> c3 --> c6 --> c7
  end

  task --> c45["4–5 · States and priors, once per task, from instructions and questions<br/>poles: low and high end of each question, prior ½ each<br/>proposed: 2–10 joint states with VLM priors, or equal priors"]:::vlm
  c45 --> c6
  c7 --> c8["8 · Available formats mixed with equal mass;<br/>expected scale answers; distribution questions normalized"]
  c8 --> out["Prediction at γ = 1, and at γ ∈ {1, 2, 4, 8, 16} fitted on the other development trials"]
```

## Runner sequence

`vlmbtom.commands.run_task`

[Representation designs](representation.md)

| Stage | Representation choice |
| --- | --- |
| Generate | One request per format and stimulus, with structural correction up to three attempts |
| Read and rate | Sample each trial’s four selective schemas and everything, validate each record, rate each valid text by forced choice, average within trial and form |
| Single-format comparison | Choose one format per trial for the comparison by agreement with `everything` and entry cost. Also compare form families by development fit. Repeat selection leaving each trial out. Read the full-fit winner again with thinking |
| Run | `--designs format_choice` or `--designs quantity_code` restricts the comparison. Default includes both |

| Tool | Default inputs |
| --- | --- |
| `forced_choice` | Cache-only frames baseline, scene text and every candidate text. |

The task runner saves direct ratings. For quantity code, average the usable proposal ratings within each trial and question.

Use the same model for both runs. After preparing the reader inputs, generate the format choices, ratings and readings, then run inference. Replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --scenes reader --designs format_choice --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

| Saved-reading stage | Inputs and outputs |
| --- | --- |
| Predict | Mix reading posteriors within each format and give every available format equal mass. The picked comparison uses the saved direct-answer choice. The equal-priors comparison reuses proposed states and likelihoods. |
| Direct comparisons | Mix saved direct ratings or request numeric answers with thinking on each text. Both use the same reading and format weights. |
| Fit and evaluate | Report γ = 1 and fitted γ for Bayesian rows. Development uses leave-one-trial-out fits; held-out uses all development trials. Compare predictions with participant means per question and pooled, with coverage and Wu outcome strata. |
| Inspect judgments | `states.json` stores state text, priors and scale answers. `likelihoods.json` keeps judgments by format, trial, state group and reading. In `direct_thinking.json`, readings are indexed by format, trial position in ids, then reading position, with [answers, error] for each. `coverage.json` lists unavailable formats by trial and their counts. |
| Check choices | `choices.json` maps trial IDs to saved format choices. `sharpness.json` gives each Bayesian row’s fitted γ in trial order. |

Inference reads `representation/choices/format_choice.json` and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings. Use `--candidates` and `--proposed-candidates` to limit formats. Both runners isolate `--trials` results under `subsets/<selection hash>/`. Inference uses `--output-dir` as its destination root when supplied.

## VLM inputs {#inputs}

| Input | What reaches the VLM |
| --- | --- |
| `frames` | Caption and evenly spaced pictures: up to 12 for Wu, eight for `baker1`, one otherwise. |
| `scene_text` | Text description of the selected scene. |
| `<design>/<candidate>` | Candidate text for this trial. |
| `frames+quantity_code` | Optional. Stimulus pictures followed by the chosen candidate’s text. |

## Scene sources

| `--scenes` | Scenes | Writes to |
| --- | --- | --- |
| `reader` (default) | Wu reads frames inline. Other tasks load the task reader’s saved readings. | `outputs/models/<model>/<task>/` |
| `truth` | Authored trial scene, using picture coordinates for the pirate task. | `outputs/models/<model>/<task>/truth_scenes/` |

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `results.py` | `load_representations(task, source, *, format_candidates)` | Load surviving format texts, direct ratings and dropped attempts by trial ID. |
| `results.py` | `save` | Write a complete JSON file before replacing the old one. Store signed infinities as strings. |

[Commands and output file contents](../experiments.md)
