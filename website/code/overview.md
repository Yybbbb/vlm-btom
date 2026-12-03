# Overview

## Terms

| Term | Meaning |
| --- | --- |
| Reading | A reader’s account of what the pictures show in one trial. |
| Candidate | One possible account considered before the reader selects a scene. |
| Support | The number of replies or label samples that produce the same scene. |

## Directory layout

| Directory | Contents |
| --- | --- |
| `src/vlmbtom/` | Importable task, reader, representation and evaluation packages |
| `src/vlmbtom/tasks/` | Trial accessors, shared stimulus drawings and the Wu frame decoder |
| `src/vlmbtom/scene_reading/` | Fixed scene readers, a separate command: turn trial pictures into scenes and check them by redrawing what the reader found and against each task's rules. |
| `src/vlmbtom/representation/` | Format proposals and readings (components 0–1), the rating-agreement ablation, and each task's agent and moves. |
| `src/vlmbtom/readouts/` | The VLM-alone forced choice, states and priors, key-step likelihoods and Bayes, the reading-weight ablations (rule check, picture agreement, whole-reading match, structured and free-text predictive checks, reweighting), and the likelihood-design ablations. |
| `src/vlmbtom/evaluation/` | Compare ratings with participant responses. |
| `src/vlmbtom/vlm/` | Send requests to the model, each at a named position of a named run; the SQLite reply cache only resumes a crashed run. |
| `src/vlmbtom/commands/` | Task runs, scene reading, data conversion and API checks |
| `data/external/` | Source materials and participant records |
| `outputs/tasks/` | Converted Aboody and Baker datasets |
| `outputs/models/<model>/<task>/` | Readings, predictions, references and fixed-reader records |
| `website/` | Bilingual MkDocs sources |

## From pictures to predictions

[How the model works](pipeline.md#flowcharts)

`run_task` rates each trial's pictures directly (the VLM-alone baseline), then proposes the trial's five formats and reads the trial into each. `infer_mental_states` runs components 4–8 on those readings. Use the same model for both runs and replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

Inference reads `ratings.json` and `representation/` of the `run_task` run and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings. The fixed scene readers (`read_scenes`) are a separate command; the model does not use them.

## Components and request defaults

| Component | Implementation |
| --- | --- |
| 0 · Representation | Propose four selective formats and everything for each trial from every frame (and, in `baker1`, the question picture). Score each format by V(R) = log P(a ∣ R) − λ C(R) and weight or pick formats by it. |
| 1 · Readings | Read the trial into every usable format three times. |
| 2 · Rules | Check field structure, types and bounds; a value that breaks them becomes undetermined. Formats have no computed entries. The rule-check ablation has the VLM write each trial's physical rules and answer them for each reading ([rule check](rule-check.md)). |
| 3 · Reading weights | Surviving readings have equal weight; the model makes no image comparison. Ablations replace the weights ([Reading weights](reading-weights.md)); six of them ask the VLM to compare a reading with the trial's pictures: claim by claim ([picture agreement](picture-agreement.md)), as a whole ([whole-reading match](whole-reading-match.md)), or through what the reading predicts for later pictures, in its own format or described in words, per step or rolled forward from the first ([predictive check](predictive-check.md)). With the rule check on, each of these is also combined with it ([combinations](reading-weights.md#combinations)). |
| 4 · States | Per trial, from the environment (the first reading, without the agent's action): 2–10 joint states, each with an answer per question. |
| 5 · Prior | A positive prior per state, given with the states and normalized. |
| 6 · Likelihood | Over at most three key steps, the product of the option probability of the move made, given the reading before that step. |
| 7 · Inference | Normalize prior × likelihood per reading (γ = 1). Mix posteriors within a format. |
| 8 · Response | Mix the formats' posteriors by exp(V(R)) or take the best V(R), for each λ; take expected scale answers and normalize distribution groups. |

[Ablations](bayesian-inference.md#ablations), off by default: equal mixing of the formats and the rating-agreement choice replace the value score; the rule check (component 2), picture agreement and the four predictive checks (component 3), the whole-reading match and behaviour weighting replace the equal reading weights and recompute every row; with the rule check on, its combination with each component 3 check adds rows too; fitted γ adds, for every row, γ fitted leave-one-trial-out; three likelihood designs read the key-step likelihood otherwise (by elimination, by move kind, by yes or no) and recompute every row.

| Operation | Protocol |
| --- | --- |
| Sampling | Every request: temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5, repetition_penalty 1.0. Seed from the run name and position. |
| format_choice | Proposal thinking/output 8,000/12,000, up to three attempts. Readings: three (0–2), output max(3,000, 512 + 16 × slots). |
| Bayes | State thinking/output 8,000/8,000, per trial. Key steps 3,000/3,256. Key-step likelihood: one token, two option orders. λ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}. Rule check (ablation): rules and check thinking/output 8,000/8,256; picture agreement (ablation) 8,000/8,256; predictive checks (ablations, structured and free text): prediction 8,000/12,000, comparison 8,000/8,256, free-text descriptions of at most 60 words; ε ∈ {0.5, 0.1, 0.01}. Whole-reading match (ablation): one token, two option orders. |
| Fixed readers | Five readings (0–4), or argmax labels plus five sampled draws. |
| Wu | Pointer/panel output 256/100. Player and box crops 320 × 320. Wall darkness and binary majority cutoffs 0.5. Glyph distance < 0.55. |
| Aboody | Egg crops 448 × 448 with half-cell padding, minimum component 12 pixels. Pirate object fill threshold 0.07. |
| Baker | Campus crops add a third-cell margin and enlarge 3×. Tracking requires half the patch pixels to match. Hall refinement allows 16 expansions. |
| Scoring | Bootstrap and split-half seed 0, interval percentiles 2.5 and 97.5. |
| Transport | A request that timed out, was aborted by the service, got HTTP 500, 502, 503 or 504, or lost its connection is sent again unchanged, three attempts in all; the last two kinds first wait 1 s after the first failed attempt, 2 s after the second. Then the item is missing and counted. Any other HTTP status (429 after its retries) or an unreachable server stops the command. |
