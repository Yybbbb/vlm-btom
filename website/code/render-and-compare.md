# Render and compare (component 3)

Render and compare weights each reading by how closely its [translated scene](scene-translation.md) matches the trial. It is run as ablations of components 0–3 ([rows and weights](reading-weights.md)): each row is the main model's row with the readings of a format weighted by one render-and-compare design in place of equal weights. It sends no requests. Its inputs are the main model's saved inference (`ablations_4_7.saved.load`) and the scene translations saved by `run_scene_translation`, one ablation per translation mode. The code is in `src/vlmbtom/ablations_0_3/render_and_compare.py`; drawing is `drawing.py`, the leaf comparison is the [built-in grader](scene-translation.md#grader)'s (`translation_grader.graded_form` and `compare`).

## Running {#running}

After `run_task`, `infer_mental_states` and `run_scene_translation` for the same model and mode:

```sh
uv run --no-sync python -m vlmbtom.commands.run_ablations_0_3 [<task> ...] --ablations render_and_compare_one_request render_and_compare_grouped
```

| `--ablations` | Translations read | Rows |
| --- | --- | --- |
| `render_and_compare_one_request` | `one_request` in `<task>/ablations_0_3/scene_translation/translations.json` | 18: `render_and_compare_one_request_<design>` ([rows](#rows)) |
| `render_and_compare_grouped` | `grouped` in the same file | 18: `render_and_compare_grouped_<design>` |
| either with `rule_check` | The rule check's weights as well | 12 more: `rule_check_<counting>_eps_<ε>_and_render_and_compare_<mode>_pictures` and `..._scenes` ([combinations](#combinations)) |

Run the ablation of each mode whose translations exist. A missing `translations.json`, a file without the mode, or translations of other trials, of other `run_task` readings or of other reading texts than the main model judged (each translation's `text_sha256` against the SHA-256 of the main model's reading text) raise an error naming the command that makes them: `run_scene_translation <task> --modes one_request grouped`, both modes, since `run_scene_translation` replaces `translations.json` with the modes it is given. `run_ablations_0_3` checks the translations of every render-and-compare ablation it is given before any check sends a request, so a missing or stale file stops a run with `rule_check` before its requests. Only the five tasks with a drawer (`wu1`, `wu2`, `baker1`, `aboody1`, `aboody2`) have translations.

`--pilot N` compares the first N trials of the scene translation pilot (`<task>/ablations_0_3/scene_translation/pilot/translations.json`, made by `run_scene_translation --pilot N` or more), writes `checks.json`, `errors.json`, `counts.json` and `diagnostics.json` to `<task>/ablations_0_3/pilot/<ablation>/`, prints the number of readings and of readings with a translated scene, and scores nothing.

## What is compared {#compared}

| Compared | What | Reference |
| --- | --- | --- |
| Pictures | Every picture drawn from the translated scene (`drawing.draw`), compared with the trial's real picture (`drawing.real_pictures`) | The real pictures |
| Scenes | The translated scene, leaf by leaf, with the grader's comparison: unordered lists matched by a minimum-cost assignment, aboody1 eggs by position and the prize as its egg's cell, the leaves the request gives away (`GIVEN`) left out | The consensus of the trial's readings in the other formats ([consensus](#consensus)); or, as an oracle ceiling, the trial's true scene (`drawing.true_scene`) |

The project's hand-written pixel decoders give the true scene itself: the Wu truth is decoded from the pictures (`tasks/wu.py` `truth`), and aboody2's `scene_reading/aboody2/pixel_check.measure` equals the true scene in all 18 trials (checked 2026-12-06). baker1 and aboody1 have no hand-written decoder of the whole scene. So there is no separate decoder row.

## Dimensions and defaults {#dimensions}

There are two default designs, `pictures` and `scenes` (which is `pictures` with scenes compared). Every other row changes one dimension of one of them, and its name says which.

| Dimension | Default | Other levels (row suffix) | Applies to |
| --- | --- | --- | --- |
| What is compared | pictures | scenes (`scenes`) | |
| Reference | consensus | true scene, oracle (`_oracle_true_scene`) | scenes |
| Metric | task metric (pictures), matching leaves (scenes) | changed pixels (`_changed_pixels`), cell distance (`_cell_distance`) | |
| Strictness | exact | 2 pixels (pictures), 1 cell (scenes) (`_tolerant`) | |
| Grouping | pooled | per part (`_per_part`) | scenes |
| Pictures used | all | key pictures (`_key_pictures`) | pictures |
| Error to weight | exp, τ = 1 | τ = 0.25, τ = 4 (`_tau_0.25`, `_tau_4`), rank (`_rank`), best only (`_best_only`) | pictures |
| Normalized | within a format | across the trial (`_across_trial`) | pictures |
| Blanks | wrong | left out (`_blanks_left_out`) | |
| Filled-in values | counted | stated only (`_stated_only`) | |
| Translation mode | | one ablation per mode, every row | |

The weighting dimensions (error to weight, normalization) are varied on pictures only, and the scene-only dimensions on scenes, to hold the number of rows. τ is chosen on all trials (`docs/adr/0003-parameters-chosen-on-all-trials.md`): each τ has its own row and there is no separate chosen row.

## Rows {#rows}

Each ablation `render_and_compare_<mode>` adds these 18 rows, `render_and_compare_<mode>_<design>`. An empty cell is the default design's value.

| Design | Compared | Reference | Metric | Strictness | Grouping | Pictures | Error to weight | Normalized | Blanks | Filled-in |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pictures` | pictures | | task metric | exact | | all | exp, τ = 1 | within format | wrong | counted |
| `pictures_changed_pixels` | | | changed pixels | | | | | | | |
| `pictures_tolerant` | | | | 2 pixels | | | | | | |
| `pictures_key_pictures` | | | | | | key | | | | |
| `pictures_tau_0.25` | | | | | | | exp, τ = 0.25 | | | |
| `pictures_tau_4` | | | | | | | exp, τ = 4 | | | |
| `pictures_rank` | | | | | | | rank | | | |
| `pictures_best_only` | | | | | | | best only | | | |
| `pictures_across_trial` | | | | | | | | across the trial | | |
| `pictures_blanks_left_out` | | | | | | | | | left out | |
| `pictures_stated_only` | | | | | | | | | | stated only |
| `scenes` | scenes | consensus | matching leaves | exact | pooled | | exp, τ = 1 | within format | wrong | counted |
| `scenes_oracle_true_scene` | | true scene | | | | | | | | |
| `scenes_cell_distance` | | | cell distance | | | | | | | |
| `scenes_tolerant` | | | | 1 cell | | | | | | |
| `scenes_per_part` | | | | | per part | | | | | |
| `scenes_blanks_left_out` | | | | | | | | | left out | |
| `scenes_stated_only` | | | | | | | | | | stated only |

`scenes_oracle_true_scene` uses the truth to weight the readings: it is a ceiling for weighting by translation accuracy, not a model.

## Pictures {#pictures}

| Rule | Detail |
| --- | --- |
| Task metric | The drawer check's metric: `rgb_error` (normalized mean squared RGB difference) for `wu1`, `wu2` and `baker1`; `class_error` (disagreement on the union of drawn and observed ink) for `aboody1` and `aboody2` (`scene_reading/comparison.py`). |
| Changed pixels | The fraction of the picture's pixels whose colour (`aboody`: class) differs. |
| Tolerant (2 pixels) | A pixel counts only where the other picture has no pixel of the same colour or class within 2 pixels (Chebyshev distance), in either direction; the task metric is then taken over those pixels alone. |
| Reading's error | The mean over the pictures used: all the trial's pictures (`baker1`'s question picture included), or its key pictures. |
| Key pictures | The pictures at which the agent's leaves differ from the previous picture's in the consensus of all the trial's translated scenes (every format voting, nothing left out), or are blank there, and the last picture. The agent's leaves are the grader's agent path: in Wu the blue player, the boxes and the held box; in `baker1` the student's cell. `aboody1` and `aboody2` have one picture. |
| No grouping | The translation parts are not separable in pixels (walls, boxes and players share the grid area), so picture rows have no per-part grouping. |

A leaf appears in the pictures that draw it: Wu `frames/t/…` and `display/t/…` in picture t; `baker1` `path/k` in pictures k to the last (each picture draws the path so far) and in the question picture when k is 0, `eating` in the last picture; every other leaf in every picture. A picture a blank appears in is handled by the blank rule ([blanks](#blanks)). To draw the other pictures, the pictures it appears in get the values of the nearest picture it does not appear in (Wu: that picture's `frames` and `display` entries, the earlier on a tie; `baker1`: the path stays at the step before the first blank one, `eating` false). Their drawings are never compared.

A stand-in never rescues a reading. Before any stand-in, the reading's stated values are drawn with every blank (every treated leaf: blanks, and filled-in leaves in `pictures_stated_only`) given a wildcard value that breaks no drawing rule by itself (`stated_fault`, `WILDCARDS`), so that `drawing.draw` decides with its own checks. If the drawer still refuses the scene, no values in the blanks make it drawable, and the reading is `undrawable`, as it is without the blanks. This applies in every task, also where every picture shows the blank and nothing else is drawn (a blank Wu goal, any blank of `aboody1` or `aboody2`, a blank first `baker1` path step).

| Task | Wildcard values |
| --- | --- |
| Wu | The grid given in the request (the true grid size); any cell inside it for the goal and the players; a neighbour inside the grid for a wall's blank cell (a wall with no stated cell is left out); no held box for a blank held list, a box of its frame for a blank held box; boxes that keep every frame's number of boxes the same and contain the frame's held boxes. So a stated cell outside the grid, a wall between cells that are not neighbours, a stated held box that is not one of its frame's stated boxes, or a frame that states another number of boxes than the others makes the reading undrawable. |
| `baker1` | The size given in the request; the path's blank steps filled through the walkable cells (`complete_path`: two stated steps i < j must be at most j − i single steps apart through them, and every stated step must be walkable); a blank cuisine one the scene does not list, a blank truck cell a free parking spot for the Korean truck and no cell for the others, blank parking spots the stated truck cells and then free walkable cells; `eating` false. A building with a blank value is left out of this check. |
| `aboody1` | The left field for the choice; the constant entrance; for a blank egg a node (the prize's when no stated egg has it, else a new one) and a cell in the field that no other egg has; for a blank prize the node of an egg no other egg shares. |
| `aboody2` | The grid given in the request; no route via the map; no land for a blank land list; a blank land cell left out; any cell off the island for the ship and the map; for the beach, the first cell that passes the drawer's check (`scene_reading.aboody2.scene.invalid`). A blank land cell could join the island, so with one a disconnected island is not decided. |

Because a path blank at step k appears in pictures k to the last, one early path blank leaves only the pictures before it: in `_blanks_left_out` most of such a `baker1` trial is not compared, and under the default rule those pictures count the blank's cost there ([blanks](#blanks)).

## Scenes {#scenes}

| Rule | Detail |
| --- | --- |
| Leaves compared | Every leaf of the reference, matched with the translated scene's by the grader (`translation_grader.compare`, both scenes in `graded_form`): `correct`, `wrong`, `blank`, `missing` (the translation's list is shorter) or `extra` (longer). Given leaves are left out, and so is every leaf the consensus has no value for. |
| Matching leaves | Error = 1 − (matching leaves / compared leaves). A missing or extra leaf does not match. |
| Tolerant (1 cell) | A cell within 1 (Manhattan) of the reference's cell matches. A `baker1` building's `size` is an extent, not a cell (`NOT_CELLS`): it is compared exactly. |
| Cell distance | The mean over the cell leaves of the Manhattan distance to the reference's cell. A cell that is missing, extra, null on one side only (a `baker1` truck off the campus), or blank and counted wrong counts as the grid's span, the largest distance between two cells of the grid. Other leaves (numbers, booleans, choices, a `baker1` building's `size`) are not in this metric. The grid size, from the true scene, is given in every translation request (the pictures' size, or the measured grid lines), so the span uses no hidden truth. |
| Per part | The error of each part of `scene_translation.GROUPS` (Wu `layout`, `agents_and_boxes`, `panel`; `baker1` `layout`, `path_and_eating`; `aboody1` and `aboody2` `layout`, `choice_and_route`), averaged equally over the parts with a compared leaf. |

### Consensus {#consensus}

A reading's consensus is the leaf-wise weighted majority over the translated scenes of the trial's other formats; the reading's own format is left out, so a misread its format's readings share never confirms itself. Each format votes with total weight 1, each of its n readings with a translated scene 1/n, as the main model mixes the formats with equal weights (ADR 0001); a reading whose translation failed has no scene and does not vote. With a single format in the trial there is no other format: the scene rows have nothing to compare, and the format is [kept at equal weights](#kept).

| Where | Rule |
| --- | --- |
| A leaf | The value with the most weight among the scenes that give one (blank leaves do not vote). A tie gives no value, and the leaf is then not compared. A null that the layout gives a meaning (a Wu `result` not shown, a `baker1` truck off the campus) is a value and votes. |
| An unordered list | The items that scenes with more than half the weight of the scenes giving the list contain. An item with a blank leaf does not vote. Items are compared without their given leaves: `aboody1` eggs are items by their cell, and the consensus eggs are numbered again from node 2. |
| A list or object no other scene gives | No value; the leaves under it are not compared. |

Key pictures use the consensus of all the trial's translated scenes, every format voting the same way, with nothing left out.

## Blanks and filled-in values {#blanks}

A blank is a leaf the translation tags `blank` (null because the reading cannot tell it).

| Rule | Pictures | Scenes |
| --- | --- | --- |
| Wrong (default) | Every picture the blank appears in costs max(worst, best + floor) (`blank_costs`): worst and best are the largest and smallest errors, under the row's measure, among the readings of the reading's own format drawn at that picture, and the floor is the format's smallest positive excess of a drawn reading's error over the best error at its picture, at any picture of the trial; in `pictures_across_trial`, the trial's (edge cases below). A picture none of the format's readings is drawn at is left out for the format's readings. | The leaf does not match; for cell distance it counts as the span. |
| Left out | The pictures it appears in are not compared; a reading with no picture left has no weight. | The leaf is not compared. |
| Filled-in counted (default) | A `filled_in` leaf counts as written. | As written. |
| Stated only | A `filled_in` leaf is treated as blank, under the default blank rule (wrong). | Treated as blank: it does not match. |

So a blank costs more than the best drawn reading of its format at that picture, on the scale of the format's misreads, even where a true scene does not redraw exactly (`aboody1` and `aboody2`, whose true scenes keep a small error); it ties a correct value only where a drawn misread of the format comes closer to the real picture than that value does. The cost comes from the format's own readings, except when they show no excess: the floor is then the trial's, so the cost can depend on other formats' readings, but the format's weights within the format do not (table below). `pictures_across_trial` compares errors between formats, so its floor is on the scale of those differences: the trial's smallest positive excess of a drawn reading over the trial's best drawn reading at its picture, every format's. Nothing crosses trials. An omission all of a format's readings share is left out for that format and cancels (ADR 0002); when the omitted leaves leave the format nothing compared (a Wu goal or wall in every reading; in `aboody1` and `aboody2`, one picture, any blank in every reading, a different leaf in each), the format is [kept at equal weights](#kept), not dropped.

| Edge case | Cost of a blank picture |
| --- | --- |
| Rows normalized within a format: the format's drawn readings differ at that picture | The worst error there (its excess over the best is at least the floor): the blank ties the format's worst reading there. |
| Rows normalized within a format: every drawn reading of the format has the same error at that picture (in Wu and `baker1` usually 0) | The best error plus the floor. |
| Rows normalized within a format: no drawn reading of the format has an excess at any picture | The best error plus the trial's floor: the smallest positive excess of any drawn reading over the best error of its own format at its picture. The format's errors are then the mean of its best errors plus the floor times each reading's share of blank pictures, so its weights within the format do not depend on the floor's size, under every mapping. |
| Rows normalized within a format: no drawn reading of the trial has an excess | The best error plus a floor of 1: as above, no weight within a format depends on it. |
| `pictures_across_trial` | The larger of the format's worst error there and its best error plus the trial's floor, the smallest positive excess of a drawn reading over the trial's best drawn reading at its picture, every format's. That floor can exceed the spread of the format's readings there, so the blank can cost more than the format's worst reading. |
| `pictures_across_trial`: no drawn reading of the trial above the trial's best at any picture | The best error plus a floor of 1. The row's weights do not depend on its size when every format with a reading compared is compared at the same pictures, or the trial's best error is the same at every picture (one picture, as in `aboody1` and `aboody2`, or every drawn reading perfect); otherwise they can. |
| None of the format's readings drawn at that picture | Left out for the format's readings. |
| None of the format's readings drawn at any picture used | The format is [kept at equal weights](#kept). |

Each reading has two drawings, and drawings of the same scene are made once: blanks as written (`as_written`, used by every picture row but `pictures_stated_only`) and filled-in leaves as blanks (`stated_only`).

## Error to weight {#weights}

Errors are compared only between readings of the same trial, never across trials.

| Mapping | Weight |
| --- | --- |
| exp (default τ = 1; also τ = 0.25 and τ = 4) | w = exp(−(e − e_min) / (τ · s)): s is the standard deviation of the errors of the weighable readings normalized together (a format's, or the trial's for `_across_trial`) and e_min the smallest of them; every weight is 1 when s = 0. τ is thus relative to the error spread among the readings the weights are compared within. |
| Rank | w = n + 1 − rank among the n weighable readings normalized together (the smallest error ranked 1; ties share their mean rank). |
| Best only | The reading or readings with the smallest error among those normalized together; the others are left out of the row. |

A weighable reading has an error and a posterior in the main model.

In the picture rows normalized within a format that use all pictures (every picture row but `pictures_key_pictures` and `pictures_across_trial`), another format's readings never change a format's weights: its errors and spread come from its own readings, and so do its blank costs, but for the trial's floor when its drawn readings show no excess, on which its weights do not depend ([blanks](#blanks)). The other rows can: the scene rows compare each reading with the consensus of the other formats, `pictures_key_pictures` compares only the key pictures, taken from the consensus of every format, and `pictures_across_trial` takes the smallest error, the spread and the blank floor over the whole trial.

| Normalization | Detail |
| --- | --- |
| Within a format (default) | Renormalized over the format's readings in the trial (`reweighting.reweighted`); the formats are then mixed with equal mass, as in the main model. |
| Across the trial | A format's mass is proportional to the mean weight of its weighed readings, renormalized over the formats that have one, and is shared among its readings in proportion to their weights (`across_trial`: the trial's readings are mixed as one format, each log weight lowered by the log of its format's number of weighed readings). With equal errors every format has equal mass, whatever its number of readings, and the row is the main model's. |

### Formats with nothing compared {#kept}

A format none of whose readings with a posterior has an error in a trial, its readings having nothing compared, is kept rather than dropped from the mixture: ADR 0002 normalizes within a format so that an omission all of a format's readings share cancels and a selective format is not punished, and dropping it would punish it. In the blanks-as-wrong picture rows (`pictures_stated_only` included) this is all of a format's drawable readings or none of them: a reading has nothing compared only when no reading of its format is drawn at any picture used (checked on 2,400 format-row cases of true scenes with random blanks: 300 with every reading nothing compared, none mixed; and on 4,800 with random filled-in leaves as well: 556 with every reading nothing compared, 149 of them in `pictures_stated_only`, none mixed).

| Normalization | Rule |
| --- | --- |
| Within a format | Its readings with a posterior and nothing compared get log weight 0 under every mapping (exp at each τ, rank, best only): equal weights, and the format its equal mass, as in the main model. |
| Across the trial | Its readings get one log weight, the log of the mean, over the trial's formats with a weighed reading, of their readings' mean weight. After `across_trial` lowers each by the log of the format's number of weighed readings, the format's mass is the mean of the other formats' masses, shared equally among its readings: it neither gains nor loses against them, and their masses keep their ratio. When no format of the trial has a weighed reading, every kept format gets log weight 0, equal mass, and the row is the main model's. |

Its undrawable and untranslated readings stay out. Where readings with nothing compared sit beside compared readings of their format (`_blanks_left_out`, the scene rows), they are left out, which is what those rows mean. `counts.json` gives per row the (trial, format) pairs kept (`kept_formats`) and their readings (`kept_readings`, among the `weighed`).

Each row then recomputes components 7–8 with the main model's code (γ = 1), as every reading-weight row does.

## Readings without a weight {#no-weight}

A reading gets no weight in a row (never a neutral one) when it has no translated scene (`no_translated_scene`), its drawing raises (`undrawable`: `drawing.draw` raises `ValueError` or `KeyError`, for a scene breaking the task's rules or of the wrong size, or `with_paths` cannot track the Wu boxes; or the stated values cannot be drawn whatever the blanks hold), nothing is left to compare (`nothing_compared`, unless its format is [kept](#kept)), it has no posterior in the main model (`no_posterior`), or a best-only row does not choose it (`not_best`). Picture rows need a drawing; scene rows do not, so an undrawable scene is still weighed in scene rows. `counts.json` gives these counts per row, so it is visible how many readings each row could weigh.

## Combinations with the rule check {#combinations}

With `rule_check` in the same invocation, the `pictures` and `scenes` rows of each mode each combine with every one of the rule check's six weightings: w = w_rule · w_render (`reweighting.rule_check_combinations`), renormalized within a format, as the [other combinations](reading-weights.md#combinations). Rows: `rule_check_<counting>_eps_<ε>_and_render_and_compare_<mode>_pictures` and `…_scenes`, twelve per mode, saved under `rule_check_and_render_and_compare_<mode>/`. A reading without either weight gets none.

## Outputs {#outputs}

| File (`<task>/ablations_0_3/`) | Contents |
| --- | --- |
| `<row>/ratings.json` | The row, as every row ([rows and outputs](reading-weights.md#rows)). |
| `render_and_compare_<mode>/checks.json` | Per trial: `id`, `key_pictures`, `span`, and by format each reading's record: `index` (in `run_task`), `error` (null, or why it has no translated scene), `blanks` and `filled_in` (numbers of leaves), `drawings` (`as_written` and `stated_only`: `touched`, the pictures blanks appear in; `undrawable`, null or why it cannot be drawn; `measures`, per picture `task`, `changed_pixels` and `tolerant` (always for `as_written`), null for a touched picture), and `scenes` (against `consensus`, of the other formats, and `true_scene`: per compared leaf `[path, outcome, tag, distance, part, cell]`). |
| `render_and_compare_<mode>/errors.json` | Per row, format, trial and reading: the error (null without one). |
| `render_and_compare_<mode>/counts.json` | Per row: `readings`, `weighed` and the readings without a weight by reason ([above](#no-weight)); `kept_formats`, the (trial, format) pairs kept at equal weights with nothing compared, and `kept_readings`, their weighed readings ([kept](#kept)). |
| `render_and_compare_<mode>/reading_weights.json` | Per row, format and trial: each reading's weight (null: no weight). Within-format rows sum to 1 over a format's readings; across-trial rows over the trial's readings, a format's readings summing to its mass. |
| `diagnostics.json` | Adds `undrawable_translated_scene` (trial, format, reading index, mode, drawing and the reason) for every undrawable drawing. |

## Limits of the drawers {#limits}

From the drawer check of 2026-12-05 (`outputs/_records/2026-12-05/drawer_check/report.md`):

- Wu and `baker1` true scenes redraw every picture exactly (error 0).
- The `aboody1` drawing is the scene reader's schematic class picture: true scenes score `class_error` 0.41–0.58 across trials, more than most misreads add, and the prize ring is drawn weakly. Only readings of the same trial are compared, which is why every weight is computed within a trial. With the 2-pixel tolerance the true scenes score 0.044–0.119 (measured 2026-12-06).
- `aboody2`'s route is compared only as whether it goes to the map: the map is drawn as "on the route" when `fetched_map` is true, and the real picture's map class follows `pixel_check`'s verdict.
