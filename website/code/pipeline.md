# Pipeline

## How the model works {#flowcharts}

For each trial the model predicts every question's rating as the expected answer under a posterior over the agent's mental states. Steps with a thick orange border are supplied by the VLM; the other steps are computed. [Ablations](bayesian-inference.md#ablations), off by default, change how component 0 combines the formats, weight the readings otherwise, read the likelihood otherwise, or fit γ.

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
    c6["6 · Likelihood of the observed behaviour under each state, given one reading, text only:<br/>product over ≤ 3 key steps of the option probability of the move made,<br/>given the reading before that step"]:::vlm
    c7["7 · Posterior per reading ∝ prior × likelihood;<br/>posteriors averaged over the readings by weight"]
    c0 --> c1 --> c2 --> c3 --> c6 --> c7
  end

  c45["4–5 · Mental states and priors, once per trial,<br/>text only (food trucks: also the question picture),<br/>from the environment: the first reading without the agent's action;<br/>2–10 joint states, each with a prior and an answer per question"]:::vlm
  c8["8 · For each λ, the formats' posteriors weighted by exp V(R), or the format with the best V(R),<br/>V(R) = log P(a ∣ R) − λ · C(R);<br/>predicted rating = expected answer under that posterior;<br/>distribution questions normalized to sum to one"]
  out["Predicted ratings for the trial"]

  pics --> c0
  task --> c0
  pics --> c1
  task --> c45 --> c6
  c3 -. "environment" .-> c45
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
| Rating agreement (ablation) | Only with `--ablations rating_agreement`: rate every valid reading by forced choice and save each trial's chosen format. |

`vlmbtom.commands.infer_mental_states`

| Stage | What happens |
| --- | --- |
| Key steps and environment | Ask each reading for its key steps; build each trial's environment from its first reading with valid key steps. |
| States and likelihood (4–6) | One state proposal per trial; one option question per state × key step × reading. |
| Predict (7–8) | Bayes per reading at γ = 1, readings mixed within a format, formats weighted or picked by V(R) for each λ; one row per single format as well. |
| Reading weights (ablations) | Only with `--ablations rule_check` (one rules request per trial, one check per reading), `picture_agreement` (one request per reading), `whole_reading_match` (two per reading), `structured_predictive_check_per_step` (two per step and reading), `structured_predictive_check_rolled_forward` (two per reading), `free_text_predictive_check_per_step` (two per step and reading), `free_text_predictive_check_rolled_forward` (two per reading) or `behaviour_explanation` (no request): every row again with those [reading weights](reading-weights.md), and with the rule check combined with each component 3 check that is on ([combinations](reading-weights.md#combinations)). |
| Likelihood designs (ablations) | Only with `--ablations likelihood_by_elimination` (6c's question asked again in round 1, then over the options left, round by round, while the move made is missing), `likelihood_by_move_kind` (two requests per stage: kind, then move within the kind) or `likelihood_by_yes_no` (two per move offered), per state × key step × reading: every row again, also under each reading weighting, with the likelihood read that way ([likelihood designs](bayesian-inference.md#likelihood-designs)). |
| Evaluate | Compare predictions with participant means per question and per headline scope, with coverage and Wu outcome strata. |

Use the same model for both runs. Replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

Inference reads `ratings.json` and `representation/` of the `run_task` run and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings. Use `--candidates` to limit formats. Both runners isolate `--trials` results under `subsets/<selection hash>/`. Inference uses `--output-dir` as its destination root when supplied.

## VLM inputs {#inputs}

| Input | What reaches the VLM |
| --- | --- |
| `frames` | Caption and every frame of the trial, in order: 9–22 for Wu, 2–33 for `baker1`, one otherwise. `baker1` adds the picture participants saw next to the questions, last, and says so. Format proposals and readings receive the same pictures. |
| Instructions | Every request carries the instruction material that CogGym's rule sends ([the rule and what each task leaves out](tasks.md#differences-from-participant-materials)). Requests that answer the participant questions (VLM alone, the rating-agreement ablation) have each module's pictures after its text, each labelled Instruction picture N, an animated GIF as all its frames; parts of the model have “[picture not shown]” at each picture. |
| Reading text | Rating-agreement ablation only: one reading's text, after the question picture where there is one: a line naming the stimulus, each object with its recognition cue, the coordinate frame if the format has one, and each entry's value or “undetermined” with its definition, its `actor` and its own coordinate convention where given. |

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `results.py` | `load_representations(folder, *, format_candidates)` | Load surviving format texts, their records and formats, and dropped attempts by trial ID from a run folder. |
| `results.py` | `save` | Write a complete JSON file before replacing the old one. Store signed infinities as strings. |

[Commands and output file contents](../experiments.md)
