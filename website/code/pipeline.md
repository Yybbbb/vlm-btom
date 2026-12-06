# Pipeline

## How the model works {#flowcharts}

For each trial the model predicts every question's rating as the expected answer under a posterior over the agent's mental states. Steps with a thick orange border are supplied by the VLM; the other steps are computed. [Ablations](bayesian-inference.md#ablations), off by default, read the likelihood otherwise or fit γ; the [ablations of components 0–3](reading-weights.md) change how component 0 combines the formats or weight the readings otherwise.

```mermaid
flowchart TB
  classDef vlm stroke:#e07b1f,stroke-width:3px

  pics["Trial pictures: every frame, in order"]
  task["Task instructions as text,<br/>questions with their answer scales"]

  subgraph F["For each of five formats: positions, grid, scene graph, predicates, everything"]
    direction TB
    c0["0 · Format: objects and entries to record for this trial,<br/>designed from the pictures, instructions and questions;<br/>no words from the answer scales"]:::vlm
    c1["1 · Three readings: values of the read entries,<br/>from the instruction text, the pictures and the format"]:::vlm
    c2["2 · Checks: values that break the declared types or frame become undetermined"]
    c3["3 · Each surviving reading written as text, all with equal weight"]
    c6["6 · Likelihood of the observed behaviour under each state, given one reading, text only:<br/>all states listed at once; the VLM writes the behaviour and its alternatives,<br/>then a percent (1–99) per state"]:::vlm
    c7["7 · Posterior per reading ∝ prior × likelihood (γ = 1);<br/>posteriors averaged over the readings with equal weights"]
    c0 --> c1 --> c2 --> c3 --> c6 --> c7
  end

  c45["4–5 · Mental states, priors and state scores, once per task,<br/>text only, from the instructions and questions:<br/>variables and levels, every combination a state;<br/>priors written as percentages; each state's answer per question"]:::vlm
  c8["8 · The five formats' posteriors averaged with equal weights;<br/>predicted rating = expected answer under that posterior;<br/>distribution questions normalized to sum to one"]
  out["Predicted ratings for the trial"]

  pics --> c0
  task --> c0
  pics --> c1
  task --> c45 --> c6
  c7 --> c8 --> out
```

## Runner sequence

`vlmbtom.commands.run_task`

[Choosing the representation](format-choice.md)

| Stage | What happens |
| --- | --- |
| VLM alone | Forced choice on every frame and the question picture, after the instructions with their pictures; each trial's questions as participants saw them (food trucks: worded for the trial's student). Sent by `run_task --send-baseline-requests` and saved in `ratings.json`; inference reads that file or `--ratings-file`. |
| Propose (0) | One thinking request per format and trial, with structural correction up to three attempts. |
| Read (1) | Three readings per format and trial (0–2), each validated. |
| Rating agreement (ablation) | Only with `--ablations rating_agreement`: rate every valid reading by forced choice and save each trial's chosen format, which `run_ablations_0_3 --ablations rating_agreement` scores ([format choice](reading-weights.md#format-choice)). |

`vlmbtom.commands.infer_mental_states`

| Stage | What happens |
| --- | --- |
| States (4–5) | Once per task, archived: variables and levels, enumerated states, priors and state scores. |
| Likelihood (6) | One written request per reading listing every state (`joint_percent`; `--likelihood` picks another method). |
| Predict (7–8) | Bayes per reading at γ = 1, readings mixed within a format, the five formats mixed with equal weights; one row per single format as well. Choosing γ and the other likelihoods are ablations. |
| Evaluate | Compare predictions with participant means per question and per headline scope, with coverage and Wu outcome strata. |

`vlmbtom.commands.run_ablations_0_3` ([ablations of components 0–3](reading-weights.md))

| Stage | What happens |
| --- | --- |
| Format choice (0) | `value_score` (no request) or `rating_agreement` (the choices `run_task` saved): the formats combined or chosen otherwise ([format choice](reading-weights.md#format-choice)). |
| Reading weights (2–3) | `rule_check` (one key-step request per reading, one rules request per trial, one check per reading), `picture_agreement` (one request per reading), `whole_reading_match` (two per reading) or `behaviour_explanation` (no request): the main model's row with those [reading weights](reading-weights.md#weights), and with the rule check combined with each component 3 check run with it ([combinations](reading-weights.md#combinations)). |
| Evaluate | Score every row as the main model is, with its paired difference from the main model ([rows and outputs](reading-weights.md#rows)). |

Use the same model for both runs. Replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

Inference reads `ratings.json` and `representation/` of the `run_task` run and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings. Use `--candidates` to limit formats. Both runners isolate `--trials` results under `subsets/<selection hash>/`. Inference uses `--output-dir` as its destination root when supplied. `run_ablations_0_3` reads the main model's `mental_states/` and writes to `<task>/ablations_0_3/`.

## VLM inputs {#inputs}

| Input | What reaches the VLM |
| --- | --- |
| `frames` | Caption and every frame of the trial, in order: 9–22 for Wu, 2–33 for `baker1`, one otherwise. `baker1` adds the picture participants saw next to the questions, last, and says so. Format proposals and readings receive the same pictures; the format proposal also states the pictures' pixel size. |
| Instructions | Every request carries the instruction material that CogGym's rule sends ([the rule and what each task leaves out](tasks.md#differences-from-participant-materials)). Requests that answer the participant questions (VLM alone, the rating-agreement ablation) have each module's pictures after its text, each labelled Instruction picture N, an animated GIF as all its frames; parts of the model have “[picture not shown]” at each picture. |
| Reading text | Rating-agreement ablation only: one reading's text, after the question picture where there is one: a line naming the stimulus, each object with its recognition cue, the coordinate frame if the format has one, and each entry's value or “undetermined” with its definition, its `actor` and its own coordinate convention where given. |

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `results.py` | `load_representations(folder, *, format_candidates)` | Load surviving format texts, their records and formats, and dropped attempts by trial ID from a run folder. |
| `results.py` | `save` | Write a complete JSON file before replacing the old one. Store signed infinities as strings. |

[Commands and output file contents](../experiments.md)
