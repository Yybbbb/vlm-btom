"""Direct-querying baselines inside this repository's pipeline: the VLM answers the participants' questions from what
participants saw, without BToM. See README.md in this folder.

- common: what every baseline shares (the questions as participants saw them, their scales, the check of a written
  answer).
- qwen3_8_flash: qwen3.8-flash in four settings, {written scores, 0/1 letter probabilities} x {thinking off, on}.
- qwen4_max: Qwen4-Max with thinking at the main model's effort, written scores.

The runs are started from scripts/ (scripts/flash_baseline.py, scripts/qwen4max_baseline.py), which set the
connection before the package is imported. Nothing in src/vlmbtom changes.
"""
