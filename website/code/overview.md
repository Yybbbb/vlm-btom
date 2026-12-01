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
| `src/vlmbtom/tasks/` | Trial accessors and shared stimulus drawings |
| `src/vlmbtom/scene_reading/` | Turn trial pictures into scenes and check them by redrawing what the reader found. |
| `src/vlmbtom/representation/` | Give proposed quantity functions access to scene objects, positions and paths. |
| `src/vlmbtom/readouts/` | Build prompts for each input and turn option probabilities into ratings. |
| `src/vlmbtom/evaluation/` | Compare ratings with participant responses. |
| `src/vlmbtom/vlm/` | Send requests to the model and reuse matching replies from SQLite. |
| `src/vlmbtom/commands/` | Task runs, scene reading, data conversion and API checks |
| `data/external/` | Source materials and participant records |
| `outputs/tasks/` | Converted Aboody and Baker datasets |
| `outputs/models/<model>/<task>/` | Predictions, references and reader records |
| `website/` | Bilingual MkDocs sources |

## From pictures to predictions

[Flowcharts of the run and of one trial](pipeline.md#flowcharts)

The direct runner compares frame, scene and candidate inputs. The [representation guide](representation.md) describes when each design proposes and fills its entries. Task-specific readers reconstruct the stimulus. The same readout and evaluation code compares model and participant ratings across tasks.

Use the same model for both runs. After preparing the reader inputs, generate the format choices, ratings and readings, then run inference. Replace `<task>` with the task ID.

```sh
uv run --no-sync python -m vlmbtom.commands.run_task <task> --scenes reader --designs format_choice --send-baseline-requests
uv run --no-sync python -m vlmbtom.commands.infer_mental_states <task>
```

Inference reads `representation/choices/format_choice.json` and writes to `outputs/models/<model>/<task>/mental_states/`. `--ratings-file` overrides only the baseline ratings.

## Components and request defaults

| Component | Implementation |
| --- | --- |
| 0 · Representation | Propose four selective schemas and everything for each stimulus. |
| 1 · Readings | Read and directly rate every usable format. Then choose one by value for chosen_by_value. |
| 2 · Rules | Fixed readers check task-specific scene constraints. Format readers check field structure, types and bounds. |
| 3 · Image comparison | Fixed readers compare redraws to pictures. Format samples receive no image-agreement score. Surviving format readings have equal weight. |
| 4 · States | Both default methods generate states per task. Poles describe scale endpoints. Proposed states cover joint answers. |
| 5 · Prior | Equal endpoint priors, normalized positive proposed priors, or equal priors on those same proposed states. |
| 6 · Likelihood | Joint thinking judges the observed action under each state on a five-level scale. |
| 7 · Inference | Normalize prior × likelihood^γ per reading. Mix posteriors within format. |
| 8 · Response | Take expected scale answers and normalize distribution groups. Bayesian all_formats_mixed rows and the mixed forced-choice and direct-thinking rows give each available format equal weight. |

Only Bayesian rows fit sharpness, including individual formats, the value choice, the mixture and equal-prior variants. Development fits exclude the predicted trial. Held-out rows repeat a fit on all development trials.

| Operation | Protocol |
| --- | --- |
| format_choice | Proposal thinking/output 8,000/12,000, up to three attempts. Ordinary reads use temperature 0.7, seeds 0–2, output max(3,000, 512 + 16 × slots). The fit winner gets one temperature-zero read with 2,000 thinking tokens added to the output limit. |
| Bayes | State thinking/output 8,000/8,000. Joint likelihood and direct thinking 3,000/3,256. |
| Fixed readers | Greedy temperature/seed 0/0 then temperature 0.7 at seeds 0–4, or argmax labels plus five sampled draws. |
| Wu | Pointer/panel output 256/100. Player and box crops 320 × 320. Wall darkness and binary majority cutoffs 0.5. Glyph distance < 0.55. |
| Aboody | Egg crops 448 × 448 with half-cell padding, minimum component 12 pixels. Pirate object fill threshold 0.07. |
| Baker | Campus crops add a third-cell margin and enlarge 3×. Tracking requires half the patch pixels to match. Hall refinement allows 16 expansions. |
| Execution and scoring | Worker startup allowance 10 s, execution 5 s per scene. Bootstrap and split-half seed 0, interval percentiles 2.5 and 97.5. |
