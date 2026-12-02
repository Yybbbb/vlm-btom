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
| `queries`, `groups` of a trial | In `baker1`, the trial's questions worded for its student. The VLM-alone baseline asks these; the parts of the model use the task's queries, worded for Harold. |
| `instruction_images` | Pictures of the instructions, in order; `instructions` marks each place with `{{picture N}}`. |
| `instructions` | Introductory hall trials record all carts open. The direct runner uses task instructions; inference uses trial instructions when supplied. |

## Differences from participant materials

- Instruction material follows CogGym's rule, copied from its [prompt builder](https://github.com/lance-ying/coggym/blob/c88401de8822bf27fbaff7246718b10ccfc702b7/evaluation/prompt_builder.py) (commit c88401d) into `vlmbtom.tasks.instruction_rule`. Each instruction screen is a module. Only `instruction` modules go in, so comprehension quizzes are left out; a module whose ID marks a tutorial, practice, demo, quiz or test trial is left out; a module that narrates a practice trial keeps its text and loses its pictures; tutorial and practice sentences are scrubbed from the text; pictures from tutorial, practice or demo folders are left out. Each module sent gives its text, then its pictures. The egg hunt and the pirates use CogGym's own modules (`instruction.jsonl`); Wu's and the food trucks' screens get the module type and ID CogGym would use (below). One departure from CogGym, in every task: a picture byte-identical to the picture sent just before it is sent once, and the text that went with the copy stays in place. The reason: the model has just been sent the same picture, and sending it once saves tokens. It drops one picture in the egg hunt and one in the food trucks (table below); a copy with other pictures in between is still sent.
- Every request that carries the instructions has this material. Requests that answer the participant questions (VLM alone, and the forced-choice ratings of reading texts in the rating-agreement ablation) also get the pictures, each labelled Instruction picture N after its module's text; animated GIFs are sent as all their frames. Requests that are parts of the model (format design, readings, states and priors, key steps, likelihoods) get the same instruction text with “[picture not shown]” at each picture.

| Task | Sent: pictures (images) | Left out: pictures (images) |
| --- | --- | --- |
| `wu1` | 6 (60) | The narrated example trial, “Here is an example grid…” to “The red player succeeded this time!” (demo modules): 8 (8). The example question page with its replay GIF: 1 (14). The comprehension questions: 1 (1). The two start pages (“Correct! You will now see 24 different scenarios…”, “Remember, …”): none. |
| `wu2` | 6 (68) | The narrated example trial, “Let's watch an example…” to “… succeeded!” (demo modules): 13 (13). The example question page with its replay GIF: 1 (19). The comprehension questions: 1 (1). The two start pages: none. |
| `aboody1` | 6 (6) | The comprehension questions (`comprehension_quiz_01`): none. The repeated picture (CogGym sends 7 (7)): `exp1-013.jpg`, the field with the arrow, with `instruction_07`, byte-identical to `exp1-007.jpg` sent just before it with `instruction_06`, whose text introduces the arrow: 1 (1). `instruction_07` keeps its text; the original survey shows the picture once. |
| `aboody2` | 5 (5) | The comprehension questions (`comprehension_quiz_01`): none. |
| `baker1` | 14 (14) | Demo screens 17 and 21 (Harold's walk and his lunch, click-through GIFs): 2 (18). The picture of screen 16: 1 (1). The repeated picture of screen 13, byte-identical to screen 12's sent just before it: 1 (1); its text, “For instance, from his current location, Harold cannot see whether the Lebanese truck is there:”, stays. The same picture on screen 20 (screen 19 in the request, “… as shown to the right.”) is sent: other pictures come between. Screen 26, “Press the "Next" button to begin.”, and the interface lines (“Press "Next" to begin an animation of Harold's path.”, “For example, click "Next" to see Harold eating lunch one day.”, the animation status lines); the click labels in the pictures. |

- Wu: each page of `instruction_pages` and the closing page is a module. Pages showing a frame of the example trial (`trials/E` in Wu 1, `trials/0` in Wu 2) are the narrated example walk-through, demo modules. The rules pages with their demonstration GIFs, the labelled helping and hindering examples (Wu 2: succeeding and failing) and the closing page are instruction modules. The comprehension questions, the example question page and the start pages are not read.
- The food-truck instructions come from the 26 familiarization screens of `expt_familiarization.m`, in order; each screen gives the lines it adds below the one before, or its whole text on a new page, without the interface lines. Each screen is a module, classified in the table below; the 23 screens sent are numbered 1–23 in the request (“Screen N of 23”). “Some videos will "pause" partway through the student's movement…” stays: it describes the trials. The pictures MATLAB drew at run time (screens 4–21) are redrawn with the campus drawer from `expt_familiarization_scenario.m` and the screens' annotations (“?”, “Aha!”, “Harold thinks...”, the arrows and the spot and truck labels) into `outputs/tasks/baker1/familiarization/`, without the click labels (“Play: click to see next step”, “Pause”); the two click-through animations are GIFs of all their frames; a path drawn without animation appears only in its final state, as participants saw it. All 18 pictures (34 images) are written; 14 (14) are sent. Differences from the MATLAB figure: square cells instead of the stretched axes, annotation labels centred on the arrow's tail and a different font. The trial frames keep the line under the map that participants saw (“Play: click to see next step”, “Pause” on the last frame).

| Screen | Module | Reason |
| --- | --- | --- |
| 1 | instruction | The campus, its food trucks and parking spaces; students choose where to walk. |
| 2 | instruction | The task, and that the examples explain the display. |
| 3 | instruction | What students want: to eat soon, walking farther only for better food. |
| 4 | instruction | The campus map. |
| 5 | instruction | The face marks the student's location. |
| 6 | instruction | Parking spots are yellow; students know every spot. |
| 7 | instruction | Trucks are labelled by their first letter; which trucks come varies by day. |
| 8 | instruction | A day with one truck and an empty spot. |
| 9 | instruction | Any truck can park in any spot. |
| 10 | instruction | Buildings are black; students know every building. |
| 11 | instruction | Buildings block the view; “?” marks the spot the student cannot see. |
| 12 | instruction | Shading marks what the student cannot see. |
| 13 | instruction | The hidden spot may hold the Lebanese truck (the same picture as screen 12, as in the source; sent once, with screen 12). |
| 14 | instruction | … or the Mexican truck. |
| 15 | instruction | … or no truck. |
| 16 | instruction text, demo picture | The text says a student can walk to see a hidden spot; the picture is the first frame of Harold's walk on screen 17, the truck hidden from the viewer by a red “?”. |
| 17 | demo | Harold walks until he sees the Lebanese truck: “Aha!” (6 frames). |
| 18 | instruction | A student may know or believe what is in a spot it cannot see (“Harold thinks...”). |
| 19 | instruction | … or guess it (“Harold thinks...”). |
| 20 | instruction | The face before and after eating; the picture shows the face before eating, as the text says (the same picture as screens 12 and 13, as in the source; sent again, as other pictures come between). |
| 21 | demo | Harold walks, sees the Lebanese truck, goes back to the Korean truck and eats (12 frames). |
| 22 | instruction | The trials show other students. |
| 23 | instruction | Layouts vary; students know buildings and spots; the viewer sees every truck, a student only those in view. |
| 24 | instruction | The task: explain each student's behaviour by preferences and beliefs. |
| 25 | instruction | Some videos pause before the student eats. |
| 26 | not sent | Only an interface line is left. |

- Wu 2 names appear with their colour wherever names appear, for example in trial 1's displayed question, “What was Alex (written in blue) intending to do?”, which its format proposals carry.
- Each food-truck trial's student has a name and pronoun from `names.m`, drawn as `run_experiment.m` draws them, `ind2sub([6 26], randperm(78))`: scenario i takes draw d of a permutation of 1–78, list `mod(d-1, 6)+1` and row `ceil(d/6)`, so the draws cycle through the six lists for each row and use rows 1–13, and no two scenarios share a name. The permutation uses seed 0 (`STUDENT_NAME_SEED`). The VLM-alone baseline asks each trial's questions with its student, for example “Select the responses that provide the best explanation for Arnold's behavior:” (“Hans' behavior” for a name ending in s, as in the source). The familiarization keeps Harold, as built (the source draws Harold or Harriet), and so do the parts of the model.
- The source analysis leaves out food-truck scenarios 11, 12, 22, 71 and 72 (`analysis_excluded`); the loader leaves them out of every run and score, so `baker1` has 73 trials.
- Wu's two options are the slider's end labels, “definitely help the red player” and “definitely hinder the red player”; the probability of help maps to 100.
- Wu direct forced choice uses the shared `wu1` question, “What was the blue player intending to do?”, in Wu 2 too, without player names. Format proposals use the displayed wording. The loader's reference scene decodes positions and display text from the PNGs alongside the authored grid.
- Wu's replay animation (`full.gif`, shown next to the question) is not sent: its frames repeat the step frames, which are all sent.
- `baker1` uses one canonical drawing across randomized participant display variants, also in the familiarization (Korean, Lebanese and Mexican in that order; face 1).
- `baker2` marks its pictures as redrawn from the published figure and its questions and instructions as reconstructed from the papers because the original response screen is unavailable.
- Pictures attached to individual queries are omitted from prompts. The option text identifies the configuration.
- `baker2` introduces the instructions with “A published paper describes what participants in a psychology experiment were told:” and asks “Which configuration of the carts is the real one?”

All other tasks introduce the instructions with “Participants in a psychology experiment read these instructions:”.

## `vlmbtom.tasks`

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `instruction_rule.py` | `sent_modules`, `marked_text`, `plain_text` | CogGym's instruction rule, copied from its prompt builder: the text and pictures sent for each module, and the instruction text with each module's pictures marked after its text, a picture byte-identical to the one sent just before it sent once. |
| `wu.py` | `human`, `load`, `parse_grid`, `repo_dir`, `trials`, `truth` | Match authored grids and animation frames to participant responses for the same trial. |
| `aboody.py` | `align_egg_record`, `human`, `labels`, `load`, `pirate_picture` | Align egg fields to picture sides and convert pirate routes to scene coordinates. |
| `wu_frames.py` | `pixels`, `with_paths` | Decode a Wu frame's player, goal and box cells and its panel text from the pixels; follow boxes and players across frames. Used for the loader's reference scene and by the fixed Wu reader. |
| `baker.py` | `human`, `load` | Campus desires share a question and retain independent scales. Beliefs and hall configurations form distributions. Each campus trial also gets the groups of its own queries. |
| `baker_pictures.py` | `truck_step`, `familiarization_picture`, `hall_still` | Shared drawings for conversion, the food-truck familiarization pictures (without click labels) and reader reconstruction. |

`vlmbtom.commands.build_aboody_tasks` aligns participant ratings with OSF scenes and writes the instruction material CogGym's rule sends. `vlmbtom.commands.build_baker_tasks` reconstructs campus animations, the familiarization screens (as modules, `FAMILIARIZATION_DEMO_SCREENS`, `FAMILIARIZATION_DEMO_PICTURES`) and hall pictures, and words each campus trial's questions for its student.
