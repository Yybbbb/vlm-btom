# VLM-BToM · VLM baseline results on six experiments

*This README is an English translation of the original Chinese README by CocoMao, which remains in the history of this folder.*

This folder holds **11 per-sample rating CSVs** of `qwen3.8-flash` on six social-reasoning experiments, for item-by-item comparison with the human ratings and with the predictions of the VLM-BToM main model. Each row is one sample of one baseline for one target in one trial. Analyses read the CSVs directly; [python/](python/) keeps the scripts that produced and checked the scores.

## Which file to use

"Repeats" is the number of samples per target per baseline within each trial. The number after each file link is its count of rating rows.

| Experiment | Trials | Targets per trial | Scale | Repeats | medium | low |
|---|---:|---|---|---:|---|---|
| Wu1 | 24 | Whether Blue intends to help or hinder Red in reaching the goal | 0–100, higher means helping | 20 | [wu1_medium.csv](wu1_medium.csv) · 1920 | [wu1_low.csv](wu1_low.csv) · 1920 |
| Wu2 | 24 | Blue's intention to help or hinder in interactions that need recursive reasoning | 0–100, higher means helping | 20 | [wu2_medium.csv](wu2_medium.csv) · 1920 | [wu2_low.csv](wu2_low.csv) · 1920 |
| Aboody1 | 19 | How much Sarah knows about the prize location in the left and right fields before choosing: `left_knowledge`, `right_knowledge` | 0–100, higher means knowing more | 20 | [aboody1_medium.csv](aboody1_medium.csv) · 3040 | [aboody1_low.csv](aboody1_low.csv) · 3040 |
| Aboody2 | 18 | How much the pirates knew about the treasure location beforehand (`pirate_knowledge`); how much location information they think the map gives (`map_knowledge`) | 0–100, higher means knowing more or a more informative map | 20 | [aboody2_medium.csv](aboody2_medium.csv) · 2880 | [aboody2_low.csv](aboody2_low.csv) · 2880 |
| Baker1 | 73 | Three desires `desire_korean/lebanese/mexican`; three initial beliefs `belief_lebanese/mexican/none`, that is, which truck the agent thinks is at the question mark, or none | 1–7, higher means preferred or more likely | 3 | [baker1_medium.csv](baker1_medium.csv) · 5256 | [baker1_low.csv](baker1_low.csv) · 2628 |
| Baker2 | 19 | Each of the six arrangements of trucks at the north, west and east spots, rated one by one, with labels such as `north_C_west_B_east_A` | 0–10, higher means the arrangement is more likely | 3 | [baker2_medium.csv](baker2_medium.csv) · 1368 | — |

## How to read the scores

| Answer format | Thinking off | Thinking on (low or medium) |
|---|---|---|
| Writes a value on the original scale | B1 | B4 |
| Probabilities of the A/B tokens at the final answer position, converted to the original scale | B2 | B3 |

`score` already follows the scale direction in the table above. B2 and B3 swap which end of the scale is labelled A and which B, so `score` needs no further flipping. `status` is kept: `direct` marks a written rating, `exact` means the probabilities of both ends could be read, and `estimated` means the probability of at least one end had to be estimated.

*Added in translation, from the scripts:* the thinking levels set `thinking_budget`, 16,000 for medium and 1,024 for low.

## Conventions for reading the files

1. Take the experiment and the thinking level from the file name. Read all medium rows; when adding a low file, take only its B3 and B4 rows. The Wu and Aboody low files reuse the B1 and B2 rows of medium; the Baker1 low file holds only B3 and B4. B1 and B2 are always marked with thinking `off`.
2. Keep `trial_id` as a string. Wu1 and Wu2 each have a single target, so `target=help_intention` can be filled in when reading; the other experiments use the `target` in the CSV. Baker1 trial numbers have gaps.
3. One sample is identified by experiment, `trial_id`, `target`, `baseline`, `thinking` and `sample_id`. For item-by-item comparison, average `score` within groups that share the first five of these, then align with the human ratings or the main model by experiment, trial and target. Keep each task's original scale.

## CSVs and the scripts that produced them

This table traces where each rating came from. The commands are written for the original experiment environment, and `$S` stands for the absolute path of the [python/](python/) folder. Wu runs start from the root of the original Wu data repository; Aboody and Baker use the main project with its tasks built. Some scripts still look for their dependencies in the directory layout of the original machine, so set those paths before rerunning elsewhere. The concurrency of 4 below is an example. Reading the CSVs needs no commands.

| CSV | Python entry point and what it does | Command |
|---|---|---|
| [wu1_medium.csv](wu1_medium.csv) | [wu1_flash_fast.py](python/wu1_flash_fast.py) · Reads the Wu1 frame sequences, samples B1–B4 and collects the 24 trials. | `python "$S/wu1_flash_fast.py" --through 24 --workers 4` |
| [wu2_medium.csv](wu2_medium.csv) | [wu2_flash_fast.py](python/wu2_flash_fast.py) · Calls the fast Wu1 version, switched to the Wu2 frame sequences and a separate cache. | `python "$S/wu2_flash_fast.py" --through 24 --workers 4` |
| [wu1_low.csv](wu1_low.csv) | [wu_low.py](python/wu_low.py) · Reads B1 and B2 of Wu1 medium and adds low B3 and B4 samples. | `python "$S/wu_low.py" --experiment 1 --workers 4` |
| [wu2_low.csv](wu2_low.csv) | [wu_low.py](python/wu_low.py) · The same entry point set to Wu2, merging the baselines without thinking with the low ratings. | `python "$S/wu_low.py" --experiment 2 --workers 4` |
| [aboody1_medium.csv](aboody1_medium.csv) | [aboody1_formal_review.py](python/aboody1_formal_review.py) · Samples B1–B4 separately for the knowledge of the left and right fields and checks the ratings. | `python "$S/aboody1_formal_review.py" --run --workers 4` |
| [aboody2_medium.csv](aboody2_medium.csv) | [aboody2_baselines_review.py](python/aboody2_baselines_review.py) · Samples B1–B4 separately for the pirates' knowledge and the map information and checks the ratings. | `python "$S/aboody2_baselines_review.py" --run --workers 4` |
| [aboody1_low.csv](aboody1_low.csv) | [aboody_low_1024.py](python/aboody_low_1024.py) · Samples low B3 and B4 for the two field targets and merges them with the existing B1 and B2. | `python "$S/aboody_low_1024.py" --experiment 1 --run --workers 4` |
| [aboody2_low.csv](aboody2_low.csv) | [aboody_low_1024.py](python/aboody_low_1024.py) · Samples low B3 and B4 for the two treasure targets and merges them with the existing B1 and B2. | `python "$S/aboody_low_1024.py" --experiment 2 --run --workers 4` |
| [baker1_medium.csv](baker1_medium.csv) | [baker1_finish_medium.py](python/baker1_finish_medium.py) · Reads the main cache, checks the three repeats of all 73 trials, fills in missing ones and exports them. | `python "$S/baker1_finish_medium.py" baker1 --run --workers 4` |
| [baker1_low.csv](baker1_low.csv) | [baker1_low_reps3_fixed.py](python/baker1_low_reps3_fixed.py) · Skips the cache of the medium pilot, calls the low entry point and exports only B3 and B4. | `python "$S/baker1_low_reps3_fixed.py" baker1 --run --workers 4` |
| [baker2_medium.csv](baker2_medium.csv) | [baker2_three_continue.py](python/baker2_three_continue.py) · Calls the Baker2 trial script, collects the three repeats of all 19 trials and checks them. | `python "$S/baker2_three_continue.py" baker2 --run --workers 4` |

**What the other scripts do**

- [wu1_flash_aligned.py](python/wu1_flash_aligned.py) defines the aligned model parameters; [wu1_flash_batch.py](python/wu1_flash_batch.py) provides the Wu prompts and the reading of scores; [wu1_b1_b4_flash_pilot.py](python/wu1_b1_b4_flash_pilot.py) provides the API endpoint and the number parsing, and the main scripts import it as well.
- [baker1_low_reps3.py](python/baker1_low_reps3.py) switches the three-repeat run to B3 and B4 with a budget of 1024; [baker1_resume_s07_rolling.py](python/baker1_resume_s07_rolling.py) provides the Baker1 trial inputs, single sampling and cache reuse. [baker2_resume_s05_b1_19_rolling.py](python/baker2_resume_s05_b1_19_rolling.py) provides the same inputs and sampling logic for Baker2.
