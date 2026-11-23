# Scene reading

## Shared reader steps

| Step | Module | Entry point |
| --- | --- | --- |
| Number objects without covering them, or crop each with its surroundings so the VLM can identify it. | `pictures.py` | `components`, `crop_context` |
| Take one most-likely reply and five seeded samples to obtain alternative scene descriptions. | `sampling.py` | `proposals`, `parse_reply` |
| Score labels in two orders to reduce order bias. Combine one label per object to form a candidate. | `sampling.py` | `score_options`, `draws` |
| Measure mismatched ink or squared colour differences to tell how closely a redraw matches the picture. | `comparison.py` | `class_error`, `rgb_error` |
| Compare each distinct valid scene once. Choose the closest redraw, then the most support, then the earliest reply. | `selection.py` | `groups`, `merge`, `score`, `select` |
| Save each trial’s reading so it can be reused. Save its reference comparison in `reading/accuracy/<reader>.json`. | `records.py` | `collect` |

## Task package interface

The four packages loaded by `vlmbtom.commands.read_scenes` provide the following hooks.

| Name | Contract |
| --- | --- |
| `ARM` | Identifies the task reader and its output subdirectory. |
| `load` | Load trials from the selected split. |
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

[Per-task packages](packages.md)
