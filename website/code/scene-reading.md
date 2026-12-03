# Scene reading

## Shared reader steps

| Step | Module | Entry point |
| --- | --- | --- |
| Number objects without covering them, or crop each with its surroundings so the VLM can identify it. | `pictures.py` | `components`, `crop_context` |
| Take five readings (0–4), each with its own seed, to obtain alternative scene descriptions. | `sampling.py` | `proposals`, `parse_reply` |
| Score labels in two orders to reduce order bias. Combine one label per object to form a candidate. | `sampling.py` | `score_options`, `draws` |
| Measure mismatched ink or squared colour differences to tell how closely a redraw matches the picture. | `comparison.py` | `class_error`, `rgb_error` |
| Compare each distinct valid scene once. Choose the closest redraw, then the most support, then the earliest reply. | `selection.py` | `groups`, `merge`, `score`, `select` |
| Save each trial’s reading so it can be reused. Save its reference comparison in `reading/accuracy/<reader>.json`. | `records.py` | `collect` |
| Check a reading against its task's [rules](#rules). | `rules.py` | `RULES`, `episode_scene` |

## Task package interface

`vlmbtom.commands.read_scenes` runs these readers as a separate command; the model does not use their readings. It runs the Wu frame reader directly and loads the four other packages, which provide the following hooks. After reading, it checks every scene against the task's [rules](#rules).

| Name | Contract |
| --- | --- |
| `ARM` | Identifies the task reader and its output subdirectory. |
| `load` | Load every trial of the task. |
| `context` | Uses instructions and trial metadata to supply details the pictures alone may omit, such as which carts are open. |
| `read_trial` | Read the pictures in order and return the selected scene and its evidence. |
| `accuracy` | Compare the finished reading with the reference so the reader never sees the answer while choosing a scene. |

## Task readers

| Task | Reader | VLM input | Selection or refinement |
| --- | --- | --- | --- |
| `wu1`, `wu2` | Frame tracking | First frame for geometry, full frames for timer and result, cell crops for colour and held-box checks | Choose the first track with the lowest redraw error. Record the separate colour check. |
| `aboody1` | `candidate_crops` | Object crops and original for field choice | Start with the closest redraw. Change one object label at a time while the redraw gets closer to the picture. |
| `aboody2` | `numbered_candidates` | Numbered foreground objects | Among minimum-error replies, require a strict majority per label and map detour, then validate the assembled scene. |
| `baker1` | `candidate_crops` | First-frame object crops and first/last face pair | Sample object labels from the crop scores. Ambiguous tracking discards all candidates. Both eating states enter redraw selection. Face-pair scores are diagnostic. |
| `baker2` | `cell_labels_path_refinement` | Numbered cells | Edit the reported sequence of numbered cells to better match the path in the picture. |


Hall refinement compares paths by redraw error, path length and cell sequence.

## Rules for fixed scene readings {#rules}

`read_scenes` passes every reading through its task's check in `rules.py` (`RULES`), which raises an error for a scene that breaks a rule; a reading the reader rejected is listed under `rejected_readings` in `reading/diagnostics.json`. The `baker1` and `baker2` readers also apply their checks while choosing a scene. The model does not use these readings.

| Task | Check | A scene passes when it has |
| --- | --- | --- |
| `wu1`, `wu2` | `check_wu_scene` | Both players' cells in every frame; box tracks that match the displayed boxes; at most one held box, which is one of the boxes; the time left in every frame; a final result; an integer grid size; a goal cell. `episode_scene` first joins the reader's tracks with its panel readings and rejects a frame without the time left, with more than one held box or with a held box that is not a box, and an episode without a final result. |
| `aboody1` | `check_egg_scene` | The reader's field checks (`aboody1/scene.py`: a chosen side; each field with its entrance, eggs on distinct cells inside the 25 × 19 field and one prize egg), and no node identifier used twice in a field (the entrance is node 1). |
| `aboody2` | `check_pirate_scene` | A positive square grid, nonempty land, and the reader's island checks (`aboody2/scene.py`): the beach on the island's edge, ship and map off the island and apart, a connected island, a true-or-false route by the map. |
| `baker1` | `check_truck_scene` | Buildings inside the map; two distinct walkable parking spots; known cuisines, each truck on a distinct spot; a path of single steps on walkable cells (pauses allowed); an eating verdict, when the reading has one, that is true or false. |
| `baker2` | `check_hall_scene` | A horizontal corridor of consecutive cells holding the entrance; north, west and east hallways from the corridor to their cart spots; a layout that matches the cell coordinates; a path of single steps from the entrance to the final cell; a true-or-false introductory flag. |

[Per-task packages](packages.md)
