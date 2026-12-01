# Pipeline

## How the model works {#flowcharts}

For each trial the model predicts every question's rating as the expected answer under a posterior over the agent's mental states. Steps with a thick orange border are supplied by the VLM; the other steps are computed.

```mermaid
flowchart TB
  classDef vlm stroke:#e07b1f,stroke-width:3px

  pics["Trial pictures"]
  task["Task instructions and questions with their answer scales"]

  subgraph F["For each of five formats: positions, grid, scene graph, predicates, everything"]
    direction TB
    c0["0 · Format: objects and entries to record for this trial,<br/>designed from the pictures, instructions and questions;<br/>no words from the answer scales"]:::vlm
    c1["1 · Three readings: values of the read entries,<br/>from the pictures and the format only"]:::vlm
    c2["2 · Checks: values that break the declared types or frame become undetermined;<br/>computed entries are calculated from the read values"]
    c3["3 · Each surviving reading written as text, all with equal weight"]
    c6["6 · Likelihood of the observed behaviour under each state, given one reading;<br/>text only; very unlikely … very likely → 0.05 … 0.95"]:::vlm
    c7["7 · Posterior per reading ∝ prior × (likelihood ÷ largest likelihood)^γ;<br/>posteriors averaged over the readings by weight"]
    c0 --> c1 --> c2 --> c3 --> c6 --> c7
  end

  c45["4–5 · Mental states and priors, once per task, text only<br/>poles: low and high end of each question, prior ½ each<br/>proposed: 2–10 joint states, each with a prior and an answer per question;<br/>or the same states with equal priors"]:::vlm
  gam["γ = 1, or the γ in {1, 2, 4, 8, 16} that best fits<br/>the development trials other than the predicted one"]
  c8["8 · Posteriors of the available formats averaged with equal mass;<br/>predicted rating = expected answer under that posterior;<br/>distribution questions normalized to sum to one"]
  out["Predicted ratings for the trial"]

  pics --> c0
  task --> c0
  pics --> c1
  task --> c45 --> c6
  gam -.-> c7
  c7 --> c8 --> out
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
