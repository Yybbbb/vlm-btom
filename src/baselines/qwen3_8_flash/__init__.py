"""qwen3.8-flash VLM-alone baseline in four settings: {written scores, 0/1 letter probabilities} x {thinking off, on}.

Every request shows what participants saw, as the package's VLM-alone baseline (run_task, frames/forced_choice) does:
the participant instructions with their pictures, every frame of the trial and the picture shown next to the
questions with the package's caption, then the trial's questions as participants saw them (a food-truck trial's own
wording, which names the student; Wu's displayed question and slider labels, which in Wu 2 name the players).

Settings (settings.CELLS):
- written_*: one request per trial asks all its items; the model writes a whole number on each item's scale, in JSON
  (the wording of the Qwen4-Max baseline). Each trial is asked RUNS = 3 times: seeds 0, 1, 2 and a question group's
  options in cyclic rotation 0, 1, 2 (Baker); the three answers are averaged. A reply that fails validation is asked
  again with the reason (ATTEMPTS times), then afresh with another seed (SEED_ROUNDS seeds), so every run gets an
  answer. (written.py)
- logits_*: each item becomes a two-option question between the two ends of its scale, asked twice: A = high end and
  B = low end, then A = low end and B = high end. The probability of the high end is read from the answer letter's log
  probability, averaged over the two orders, and mapped onto the scale: min + (max - min) * P(high). Baker's belief
  possibilities are each asked as very likely / very unlikely, and the three are then normalized like the human
  ratings. Letters are read by the package's rule (client.score_options): each letter's best log probability among the
  top 5 of the first answer token; a letter missing from them takes the residual mass, capped at the smallest
  probability returned. (logits.py)
- Thinking on: the thinking of the flash main model (thinking_budget 16000, the thinking sampling parameters).
  qwen3.8-flash returns no log probabilities when it thinks (checked 12-06), so logits_think reads in two steps:
  (1) the request with thinking on gives the model's reasoning; (2) the same request with thinking off continues the
  model's own turn after that reasoning (a partial assistant message "<think>reasoning</think>") for one token, and the
  letters are read there. When neither letter is among the top 5, step 1 is sampled again with another seed.

Every request is asked in a named run at a position (stage baseline/written: trial, run, seed, attempt; stage
baseline/letters: trial, item, order, seed, step), as the package's client requires; a run's name is saved in its
results folder (run.json).

Results go to outputs/baselines/qwen3.8-flash/<cell>/<task>/ (pilot trials under pilot/, the concurrency test under
bench/), scored by the package (vlmbtom.evaluation.scoring.score); report.py compares the settings with the flash main
models. The connection (key, endpoint, reply cache, concurrency) is set by the entry script scripts/flash_baseline.py.
"""
