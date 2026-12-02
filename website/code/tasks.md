# Tasks and data

## Questions and trials

Every command uses all trials of each task.

| Task | Response | Trials |
| --- | --- | --- |
| `wu1` | Help or hinder (0–100) | 24 |
| `wu2` | Help or hinder (0–100) | 24 |
| `aboody1` | Knowledge of the prize egg in each field (0–100) | 19 |
| `aboody2` | Pirate and map knowledge (0–100) | 18 |
| `baker1` | Three desires and a three-way belief distribution (1–7 ratings) | 73 (scenarios 11, 12, 22, 71 and 72 left out) |
| `baker2` | Which of six cart configurations is real? (0–10 each) | 19 |

## Task format

| Accessor or field | Shape and use |
| --- | --- |
| `load` | Task instructions, tagged queries with bounds and endpoint labels, ordered trials with IDs, images and truth. |
| `human` | For each trial and question, ratings follow the participant ID order. A null marks a missing response. |
| `groups` | Shared question, ordered tags and options for a distribution or independently scored ratings. |
| `mid_label` | Optional query label for the scale midpoint. |
| `question_images` | In `baker1`, the trial-level response picture goes, labelled Question picture, with every request that shows the trial or uses its questions (except the key-step option questions). |
| `instruction_images` | Pictures of the instructions, in order; `instructions` marks each place with `{{picture N}}`. |
| `instructions` | Introductory hall trials record all carts open. The direct runner uses task instructions; inference uses trial instructions when supplied. |

## Differences from participant materials

- Every request that carries the instructions has all screens participants saw before the trials, in order and in full: instruction and example pages, the example question, the comprehension questions with their options and correct answers, and the start pages. Requests that answer the participant questions (VLM alone, and the forced-choice ratings of reading texts in the rating-agreement ablation) also get their pictures in place, labelled Instruction picture N; animated GIFs are sent as all their frames (Wu 1: 83 pictures, Wu 2: 101, egg hunt: 7, pirates: 5, food trucks: 34). Requests that are parts of the model (format design, readings, states and priors, key steps, likelihoods) get the instruction text with “[picture not shown]” at each picture.
- The food-truck instructions are the 26 familiarization screens of `expt_familiarization.m`, in order; each screen gives the lines it adds below the one before, or its whole text on a new page, including the animation status lines. The pictures MATLAB drew at run time (screens 4–21) are redrawn with the campus drawer from `expt_familiarization_scenario.m` and the screens' annotations into `outputs/tasks/baker1/familiarization/`; the two click-through animations are GIFs of all their frames; a path drawn without animation appears only in its final state, as participants saw it (18 pictures, 34 images). Differences from the MATLAB figure: square cells instead of the stretched axes, annotation labels centred on the arrow's tail and a different font.
- Wu 2 names appear with their colour, for example “Alex (written in blue)”, wherever names appear.
- The food-truck belief question keeps its header line “Select the responses that provide the best explanation for Harold's behavior:”.
- The source analysis leaves out food-truck scenarios 11, 12, 22, 71 and 72 (`analysis_excluded`); the loader leaves them out of every run and score, so `baker1` has 73 trials.
- Wu uses two hand-phrased alternatives, “To help the red player” and “To hinder the red player”.
- Wu direct forced choice uses the shared `wu1` question. Format proposals use the displayed wording. The loader's reference scene decodes positions and display text from the PNGs alongside the authored grid.
- `baker1` uses one canonical drawing across randomized participant display variants, also in the familiarization (Harold; Korean, Lebanese and Mexican in that order; face 1).
- `baker2` marks its pictures as redrawn from the published figure and its questions and instructions as reconstructed from the papers because the original response screen is unavailable.
- Pictures attached to individual queries are omitted from prompts. The option text identifies the configuration.
- `baker2` introduces the instructions with “A published paper describes what participants in a psychology experiment were told:” and asks “Which configuration of the carts is the real one?”

All other tasks introduce the instructions with “Participants in a psychology experiment read these instructions:”.

## `vlmbtom.tasks`

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `wu.py` | `human`, `load`, `parse_grid`, `repo_dir`, `trials`, `truth` | Match authored grids and animation frames to participant responses for the same trial. |
| `aboody.py` | `align_egg_record`, `human`, `labels`, `load`, `pirate_picture` | Align egg fields to picture sides and convert pirate routes to scene coordinates. |
| `wu_frames.py` | `pixels`, `with_paths` | Decode a Wu frame's player, goal and box cells and its panel text from the pixels; follow boxes and players across frames. Used for the loader's reference scene and by the fixed Wu reader. |
| `baker.py` | `human`, `load` | Campus desires share a question and retain independent scales. Beliefs and hall configurations form distributions. |
| `baker_pictures.py` | `truck_step`, `familiarization_picture`, `hall_still` | Shared drawings for conversion, the food-truck familiarization pictures and reader reconstruction. |

`vlmbtom.commands.build_aboody_tasks` aligns participant ratings with OSF scenes. `vlmbtom.commands.build_baker_tasks` reconstructs campus animations, the familiarization screens and hall pictures.
