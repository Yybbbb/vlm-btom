# Tasks and data

## Questions and development trials

Positions start at one. For Aboody and Baker, every fourth trial after the first joins development; the remaining positions are held out.

| Task | Response | Development positions |
| --- | --- | --- |
| `wu1` | Help or hinder (0–100) | All |
| `wu2` | Help or hinder (0–100) | All |
| `aboody1` | Knowledge of the prize egg in each field (0–100) | 1, 5, 9, … |
| `aboody2` | Pirate and map knowledge (0–100) | 1, 5, 9, … |
| `baker1` | Three desires and a three-way belief distribution (1–7 ratings) | 1, 5, …, 77 |
| `baker2` | Which of six cart configurations is real? (0–10 each) | 1, 5, 9, 13, 17 |

!!! warning "Held-out trials"
    `outputs/tasks/<task>/data.json` and the picture folders contain every trial without an access guard. The egg check (`--check-pictures dev` or `all`) reads held-out pictures with `all`. Task accessors require `allow_heldout=True` outside development.

For `aboody1`, `aboody2` and `baker1`, pass `--heldout` to `read_scenes`, `run_task` and `infer_mental_states`, in order, to select only held-out trials. Development is the default. Results go under `outputs/models/<model>/<task>/heldout/`. Each scoring appends to `outputs/heldout_runs.jsonl`. Fit-selected formats use the same model and task’s saved development choice. Each fitted γ uses all development trials. The summary identifies unavailable fitted rows. Value selection uses each trial’s predictions.

## Task format

| Accessor or field | Shape and use |
| --- | --- |
| `load` | Task instructions, tagged queries with bounds and endpoint labels, ordered trials with IDs, images and truth. |
| `human` | For each trial and question, ratings follow the participant ID order. A null marks a missing response. |
| `groups` | Shared question, ordered tags and options for a distribution or independently scored ratings. |
| `mid_label` | Optional query label for the scale midpoint. |
| `question_images` | In `baker1`, the trial-level response picture accompanies the frames and scene-text controls. |
| `instructions` | Introductory hall trials record all carts open. The direct runner uses task instructions. The joint likelihood and direct-thinking readout use trial instructions when supplied. |

## Differences from participant materials

- Wu uses two hand-phrased alternatives, “To help the red player” and “To hinder the red player”.
- Wu direct forced choice uses the shared `wu1` question. Format proposals and direct thinking use the displayed wording. Both scene sources decode positions and display text from PNGs alongside the authored grid.
- The campus builder keeps the fullest familiarization paragraphs and strips animation status lines.
- `baker1` uses one canonical drawing across randomized participant display variants.
- `baker2` marks its pictures as redrawn from the published figure and its questions and instructions as reconstructed from the papers because the original response screen is unavailable.
- Pictures attached to individual queries are omitted from prompts. The option text identifies the configuration.
- `baker2` introduces the instructions with “A published paper describes what participants in a psychology experiment were told:” and asks “Which configuration of the carts is the real one?”

All other tasks introduce the instructions with “Participants in a psychology experiment read these instructions:”.

## `vlmbtom.tasks`

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `wu.py` | `human`, `load`, `parse_grid`, `repo_dir`, `trials`, `truth` | Match authored grids and animation frames to participant responses for the same trial. |
| `aboody.py` | `align_egg_record`, `human`, `labels`, `load`, `pirate_picture`, `split_at` | Align egg fields to picture sides and convert pirate routes to scene coordinates. |
| `baker.py` | `human`, `load` | Campus desires share a question and retain independent scales. Beliefs and hall configurations form distributions. |
| `baker_pictures.py` | `truck_step`, `hall_still` | Shared drawings for conversion and reader reconstruction. |

`vlmbtom.commands.build_aboody_tasks` aligns participant ratings with OSF scenes. `vlmbtom.commands.build_baker_tasks` reconstructs campus animations and hall pictures.
