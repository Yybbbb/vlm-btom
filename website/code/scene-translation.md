# Scene translation (component 3)

Render and compare needs each reading as its task's scene. Scene translation turns one reading into that scene with a text-only VLM request that sees no picture and no truth. The translator writes the task's layout ([layouts](#layouts)); code adds the Wu fields that follow from the frames, so every saved scene has the layout `drawing.true_scene` returns and `drawing.draw` can redraw every picture from it. A built-in grader compares what the translator wrote with the same part of the trial's true scene. The code is in `src/vlmbtom/ablations_0_3/scene_translation.py` (layouts, request, structure check, modes, records) and `translation_grader.py` (grader); the command is `run_scene_translation`.

## The request {#request}

| Part, in order | Content |
| --- | --- |
| Instructions | The trial's instruction text without its pictures, as the checks receive it. |
| Pictures | "The trial has N pictures (Frame 0 to Frame N − 1, in the order shown). You do not see them." followed by their size in pixels read from the files, the sentence component 0's proposal states (`proposer.picture_size`, e.g. "The frames are 647 × 407 pixels."). |
| Reading | The reading text exactly as components 4–8 receive it. |
| Format definitions | The format's objects, coordinate frame and entry definitions, only when the text does not already carry the frame and every definition. A reading written by `run_task` always carries them. |
| Scene layout | The task's fixed description: the fields and their meanings, the cell coordinate convention and how cells sit in the picture ([layouts](#layouts)), then the scene's JSON form with each value's type. |
| Grid measured in this trial's picture | `aboody1` and `aboody2` only ([grid geometry](#grid-geometry)). |
| Part asked (grouped mode) | The parts in order, the part asked and its JSON form; from the second part on, the parts translated before it, as JSON. |
| Task | Fill in every value the reading states or implies, converting other units, frames or names into the layout's with the geometry given. A coordinate frame that covers the whole picture spans the picture's real size, so its positions are scaled by the picture's size over the frame's extent; where the reading's cell grid and the given grid geometry disagree, the given geometry wins. Null only for a value that cannot be known; tag every value ([reply](#reply)). The whole-scene request opens "Translate the reading into one scene of this layout"; a part's request opens "Translate this part of the scene from the reading", and its example tag paths are paths of that part. |

Thinking follows `VLM_THINKING`: the request does not set `enable_thinking`, and with the switch on the client sends its default budget, 16,000 (`DEFAULT_THINKING_BUDGET`). The reply is JSON with `max_tokens` 131,072 (`SCENE_TRANSLATION_TOKENS`, the service's maximum `MAX_OUTPUT_TOKENS`), the reply room after thinking. A reply the service cut off (finish reason `length`) is a structure fault and gets the one correction.

## Layouts {#layouts}

| Task | Fields the translator writes | Cells in the picture |
| --- | --- | --- |
| `wu1`, `wu2` | `grid` (width, height), `walls` (each the two neighbouring cells it separates), `goal`, `frames` (per picture: `red`, `blue`, `boxes`), `display` (per picture: `time_left`, `result`, `held`) | Cell [x, y]: column x from 0 at the left, row y from 0 at the top; 80-pixel cells, cell [x, y] covering pixels 80x + 3 to 80x + 82 across and 80y + 3 to 80y + 82 down; a picture is 80 · width + 7 + 160 by 80 · height + 7 pixels (grid, 7-pixel walls, 160-pixel panel). From `scene_reading/wu/render.py`. |
| `baker1` | `size`, `buildings` (`origin` bottom-left cell, `size`), `parking_spots` (two), `trucks` (one per cuisine: `cuisine`, `cell`), `path` (a cell per picture), `eating` (in the last picture) | Cell [x, y]: column x from 1 at the left, row y from 1 at the bottom; 48-pixel cells, centre of cell [x, y] at pixel (48x, 48(height + 1 − y)); a picture is 48(width + 1) by 48(height + 1) + 48 pixels (map, then the play strip). From `tasks/baker_pictures.py`. |
| `aboody1` | `choice`, `left` and `right` (each `entrance` [1, 0, 0], `eggs` as [node, x, y], `prize_node`) | Eggs on grid-line crossings: x = 0–24 from the field's inner edge outward, y = 0–18 from the bottom up; lines about 11.2 pixels apart, inner edges near pixel columns 303 and 448, bottom lines near row 238. From `tasks/aboody.py` and `scene_reading/aboody1/grid.py`. |
| `aboody2` | `width`, `height`, `land` (island cells but the beach), `beach`, `ship`, `map`, `fetched_map` | Cell [x, y]: column x from 0 at the left, row y from 0 at the top, between column lines x and x + 1 and row lines y and y + 1. |

Null means blank everywhere except where the layout gives it a meaning: a Wu display `result` (no result shown) and a `baker1` truck's `cell` (the truck is not on the campus).

For `baker1`, `aboody1` and `aboody2` the translator writes `drawing.true_scene`'s whole layout. For `wu1` and `wu2`, `derived` adds the rest of it from the frames: `boxes` (each box's start and end), `box_tracks` and `red_path`, `blue_path` by `tasks/wu_frames.with_paths`, the function that builds the true scene's, and each display entry's `boxes` copied from its frame. When any frame cell they need (a player or a box) is blank, `boxes`, `box_tracks` and both paths are null; a blank frame gives its display entry null `boxes`. The derived fields have no tags and are not graded.

### Grid geometry measured per picture {#grid-geometry}

In `aboody1` and `aboody2` the grid's place in the picture moves by about a pixel between trials (6 distinct `aboody1` grids over 19 trials, 8 distinct `aboody2` grids over 18). Their request therefore carries the grid measured in the trial's picture by the scene reader's own code, from grid lines alone and never from objects: the pixel position of every grid line and the mean spacing. `aboody1`: `scene_reading/aboody1/grid.locate`, the vertical and horizontal lines of each field. `aboody2`: `scene_reading/aboody2/grid.boundaries`, the column and row lines, which also give the grid's number of columns and rows. In `wu1`, `wu2` and `baker1` the grid's place follows from the grid size, so the layout description's formulas suffice; with the picture size they also give the grid size.

## The reply and its tags {#reply}

`{"scene": <the scene>, "tags": {<path>: "stated" | "filled_in" | "blank"}}`. A path is the keys and list indices from the top of the scene joined with `/`. A path's tag covers every value under it and a longer path overrides a shorter one, so `{"frames": "stated", "frames/5/red": "filled_in"}` tags every value in `frames` stated except `frames/5/red`. `stated`: the reading gives the value (in any unit, frame or wording); `filled_in`: worked out from what it gives; `blank`: null because it cannot be known. The example paths in each request (`PATH_EXAMPLES`) lie in what that request asks for and exist in every trial's scene.

## Structure check {#structure-check}

| Rule | Fault, for example |
| --- | --- |
| The reply was not cut off at `max_tokens` (finish reason `length`) | `the reply was cut off at the limit of 131072 tokens` |
| The reply is one JSON object with exactly `scene` and `tags`; a repeated key is refused | `the reply is not one valid JSON object: duplicate JSON key: tags` |
| The scene and each object in it have exactly the layout's keys | `the scene: missing keys beach` |
| Each value has its field's type or is null: a pair is two integers; integers, booleans, enum strings; a list or object | `ship: expected [x, y], two integers, or null` |
| The lengths the layout fixes: one entry per picture (`frames`, `display`, `path`), two cells per wall, two parking spots, three trucks, three numbers per egg and entrance | `frames: has 2 entries; the layout has one per picture (12)` |
| Every tag key names a part of the scene, every value gets a tag | `ship has no tag` |
| A value tagged `blank` is null; a null is `blank` unless the layout gives null a meaning | `ship is null, which here means blank, but is tagged stated` |
| Wu: frames whose cells are all given let `with_paths` track the boxes | `frames: the number of boxes changes between frames` |

The tags are checked even when the shape is not, so every fault goes into the one correction; only the null rule is skipped under a value whose type failed or a key the layout does not have. A reply with faults is sent back once: the same request followed by the faults (at most 20 shown) and "Return the complete JSON object." A transport failure gets no correction. The task's rules (`scene_reading/rules.py`) are not checked: a translated scene may break them, and render and compare sees that when `draw` raises.

## Modes {#modes}

| Mode | Requests per reading |
| --- | --- |
| `one_request` | One, for the whole scene. |
| `grouped` | One per part, in the order below; each part's request shows the parts translated before it; the parts are merged into one scene in the layout's order. The translation stops at the first part still invalid after its correction. |

| Task | Parts, in order, and the fields each holds (`GROUPS`) |
| --- | --- |
| `wu1`, `wu2` | `layout`: `grid`, `walls`, `goal`; `agents_and_boxes`: `frames` and `held` of every `display` entry; `panel`: `time_left` and `result` of every `display` entry |
| `baker1` | `layout`: `size`, `buildings`, `parking_spots`, `trucks`; `path_and_eating`: `path`, `eating` |
| `aboody1` | `layout`: `left`, `right`; `choice_and_route`: `choice` |
| `aboody2` | `layout`: `width`, `height`, `land`, `beach`, `ship`, `map`; `choice_and_route`: `fetched_map` |

Each request is asked at the position `stage="scene_translation"` with the task, trial, format, the reading's index in `run_task`, the part (`group`, grouped mode only) and the attempt (1, then 2 for the correction).

## Records and leaves {#records}

One record per reading: `scene` (`drawing.true_scene`'s layout, derived Wu fields included; a blank value is null), `tags` (`{leaf path: tag}` for every leaf the translator wrote), `faults` (the structure faults left after the correction), `mode` and `text_sha256` (the SHA-256 of the reading's text, `text_hash`, so that render and compare refuses translations of other texts). A reply still invalid after its correction, or failed in transport, gives `scene` null and `tags` `{}` with its faults; it is never replaced by a default. A grouped translation that stopped also keeps `parts`, the valid parts translated before the failing one (`{part: {"scene", "tags"}}`), for diagnosis only.

`leaves(scene)` yields every leaf with its path. A leaf is null, a boolean, a number, a string, or a list of exactly two numbers (a cell or point); objects and other lists are recursed into. Paths join keys and list indices with `/`: `frames/3/red`, `display/2/time_left`, `trucks/1/cell`, `path/4`, `eating`. A null where the layout has a list or object is one blank leaf at that path; an empty list has no leaf.

## The built-in grader {#grader}

`grade(task, trial, record)` compares what the record's translator wrote (`written(task, scene)`) leaf by leaf with the same part of `drawing.true_scene(task, trial)`.

| Step | Rule |
| --- | --- |
| `aboody1` eggs | Graded by position: each egg [node, x, y] becomes a cell [x, y], one leaf with a Manhattan distance (tagged blank if x or y is, else filled_in if either is), and its node; `prize_node` becomes the cell of the egg it names, and a `prize_node` naming no single egg grades wrong unless tagged blank. |
| Order | Every list whose order means nothing is matched by a minimum-cost assignment (Hungarian method) between the true and the translated items: a pair of items costs the number of its graded leaves that are not correct, then its summed Manhattan distance, with lists inside the items matched the same way. The distance is weighted below one wrong leaf over a whole assignment, so the assignment with the fewest wrong leaves always wins and the distance only breaks ties; what is left of the longer list comes last. These lists: Wu `walls` and each wall's two cells, the `boxes` and the `held` box of each picture; `baker1` `buildings`, `parking_spots`, `trucks`; `aboody1` `eggs`; `aboody2` `land`. |
| Given leaves | Leaves the request gives away are reported `given` and left out of every count but `given`: the grid size where the picture size (Wu `grid`, `baker1` `size`) or the measured grid lines (`aboody2` `width`, `height`) give it, `aboody1`'s constant `entrance`, and `aboody1`'s egg nodes (labels the reading cannot give). |
| Outcome per true leaf | `correct` or `wrong`; `blank` where the translated leaf is tagged blank or lies under a blank list or object; `missing` where the translation's list is shorter. Where both leaves are pairs, the Manhattan distance. |
| Extra | A translated leaf of a longer list than the truth's is `extra`. |
| Counts | In all (`given` included); by tag, the outcomes that tag can have (`stated` and `filled_in`: correct, wrong, extra and `correct_share` = correct / (correct + wrong + extra); `blank`: blank, extra; a missing leaf has no translated leaf and so no tag); by part of `GROUPS`, the outcome counts and `correct_of_all` = correct over all the part's graded leaves. |
| Agent path error | Over the agent path's leaves: the outcome counts, the number of true leaves, the summed distance of its pair leaves, and error = 1 − correct / (true leaves + extra). |

| Task | Agent path |
| --- | --- |
| `wu1`, `wu2` | The blue player's cell, the boxes and the held box in every picture (`frames/*/blue`, `frames/*/boxes`, `display/*/held`): the blue player helps or hinders by moving boxes |
| `baker1` | The student's cell in every picture (`path`) |
| `aboody1` | The field chosen (`choice`); the layout has no route |
| `aboody2` | Whether the route goes to the map (`fetched_map`); the route's curve is not in the layout, and its stops (ship, map, beach) are layout fields |

A record without a scene is not graded: every result is null and `error` gives its faults. Grade paths are those of the matched scenes.

The grader's form and comparison are public for [render and compare](render-and-compare.md), which compares translations with other reference scenes: `graded_form` puts a scene, with a record's tags, in the grader's form (the `aboody1` eggs and the unordered lists as above), and `compare` gives each leaf's outcome against any reference scene in that form; `grade` uses both.

## Running {#running}

```sh
uv run --no-sync python -m vlmbtom.commands.run_scene_translation [<task> ...] [--modes one_request grouped] [--pilot N] [--run NAME]
```

The tasks default to the five with a drawer (`wu1`, `wu2`, `baker1`, `aboody1`, `aboody2`), `--modes` to both. It reads only `run_task`'s saved readings (`outputs/models/<model>[-thinking]/<task>/representation/`, folder chosen by `VLM_THINKING`), not the main model's saved inference that `run_ablations_0_3` loads first, so it can run as soon as `run_task` has. Every valid reading of every trial is translated, or of the first N trials with `--pilot N`. `--run NAME` names the run ([resume](../experiments.md#resume-a-crashed-run)).

| File (`<task>/ablations_0_3/scene_translation/`) | Contents |
| --- | --- |
| `translations.json` | The trial IDs, `pilot` (N or null), and per mode, per trial, by format: each reading's index in `run_task` and its record. |
| `grades.json` | The trial IDs, `pilot`, and per mode, per trial, by format: each record's grade. |
| `diagnostics.json` | `corrected_scene_translation` (the first attempt's faults of a reply valid after its correction) and `invalid_scene_translation` (a reply still invalid, or failed in transport), with the trial, format, reading index, part and mode. |
| `run.json` | The run name. |

A pilot writes the same files to `<task>/ablations_0_3/scene_translation/pilot/`, so it never replaces a full run's files; a full run given the pilot's `--run` reuses its stored replies.

Requests over all trials, without corrections, at most (15 readings per trial):

| Task | Trials | `one_request` | `grouped` |
| --- | --- | --- | --- |
| `wu1` | 24 | 360 | 1,080 |
| `wu2` | 24 | 360 | 1,080 |
| `baker1` | 73 | 1,095 | 2,190 |
| `aboody1` | 19 | 285 | 570 |
| `aboody2` | 18 | 270 | 540 |
