# Per-task packages

Within `vlmbtom.scene_reading`, Wu’s `__init__.py` contains the package description. Each other package’s `__init__.py` exports its [driver hooks](scene-reading.md).

## `wu`

Wu shares the sampling schedule and runs its own crop, tracking, selection and logging loop. `read_scenes wu1` or `wu2` runs it, then the pixel check.

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `grid.py` | `edge_scores`, `lines_grid`, `patches`, `trimmed_lines` | Locate grid lines so the same cell can be cropped from successive frames. |
| `panel.py` | `read_panel`, `rectangle`, `save_crop` | Read timer and result from each full frame. Cell crops support separate colour and held-box checks. |
| `pointing.py` | `initial_scene`, `prompt`, `validate` | Propose first-frame locations and validate them before tracking. |
| `tracking.py` | `track_objects` | Match first-frame objects to later cells and measure how well those tracks reproduce the frames. |
| `scene.py` | `canonical`, `invalid_reason` | Check whether the moves recorded across frames are possible, on the tracks that `with_paths` ([tasks](tasks.md)) joins. |
| `reader.py` | `read_trials` | Save each selected episode and its request log so failed readings can be traced to a trial. |
| `pixel_check.py` | `compare` | Check the reader independently against the colours and symbols `pixels` ([tasks](tasks.md)) decodes from the frames, and for `wu1` the authored moves. |

## `aboody1`

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `experiment.py` | `context` | Use the arrow in the instructions as a template for redrawing the chosen field. |
| `grid.py` | `locate` | Locate the grid intersections so eggs can be reported by row and column. |
| `render.py` | `Reconstruction`, `Reconstruction.error` | Draw each proposed egg field on the measured grid to count differences from the picture. |
| `scene.py` | `compare`, `invalid` | Reject impossible egg layouts and compare the selected fields with the trial reference. |
| `crops.py` | `classify`, `refine`, `samples` | Use crop scores to sample object identities, then test label changes against the whole picture. |
| `objects.py` | `detect`, `assemble` | Locate visible objects and assemble an egg-field scene from their labels. |

## `aboody2`

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `experiment.py` | `accuracy` | Use the picture to check the reading. Save the author’s four quantities alongside that check for comparison. |
| `grid.py` | `boundaries` | Locate sea-grid boundaries to map cells to picture coordinates. |
| `numbered.py` | `assemble`, `display` | Number regions so the reader can name objects without estimating their coordinates. |
| `reader.py` | `select` | Select a valid scene from the numbered-region replies by redraw error and consensus. |
| `render.py` | `Reconstruction`, `Reconstruction.error` | Place the proposed objects on the measured sea grid and compare the redraw with the original. |
| `scene.py` | `invalid`, `neighbors`, `quantities` | Check island geometry and measure island size and route distances for the inferred scene. |
| `pixel_check.py` | `measure` | Measure the island and route directly from pixels to obtain an independent reference. |
| `evaluation.py` | `compare` | Compare each reported field with the pixel measurement to locate errors in the reading. |

## `baker1`

| Module | Entry point | Use |
| --- | --- | --- |
| `experiment.py` | `read_trial` | Run first-frame object crops on the same ordered animation. |
| `perception.py` | `geometry`, `track` | Use the playback band to estimate cell spacing. Follow the first-frame face texture to recover the student’s route. |
| `reader.py` | `read` | Combine identical campus scenes so all samples that produced a scene count towards its support. |
| `evaluation.py` | `assess` | Check selected fields against trial truth. |

## `baker2`

| Module | Entry point | Use |
| --- | --- | --- |
| `experiment.py` | `context` | Trial instructions take precedence when setting cart availability. |
| `grid.py` | `locate` | Locate walkable cells and cart spots to establish where the reported route can go. |
| `reader.py` | `read` | Compare redraws of valid routes to identify the one that best reproduces the hall picture. |
| `refinement.py` | `refine` | Add or remove a detour, or alter the final step, to see whether the route better matches the picture. |

## Commands

| Module | Purpose |
| --- | --- |
| `python -m vlmbtom.commands.run_task <task>` | Rate the trial pictures directly (VLM alone) and read each trial into its proposed formats |
| `python -m vlmbtom.commands.infer_mental_states <task>` | Infer mental states from those readings (components 4–8) |
| `python -m vlmbtom.commands.read_scenes <task>` | Run a fixed scene reader and check its readings against the task's rules; separate from the model |
| `python -m vlmbtom.commands.build_aboody_tasks` | Convert Aboody materials |
| `python -m vlmbtom.commands.build_baker_tasks` | Rebuild Baker tasks and images |
| `python -m vlmbtom.commands.check_api` | Check API connectivity |
