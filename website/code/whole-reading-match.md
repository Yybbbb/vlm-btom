# Whole-reading match (the A/B check)

Ablation `whole_reading_match` ([reading weights](reading-weights.md#weights)), run by `run_ablations_0_3` on the main model's saved readings (`src/vlmbtom/ablations_0_3/whole_reading_match.py`), after the rule check and picture agreement when they are run. One option question per reading, thinking off: it reads the answer letter from the first output token (one output token), so it cannot think.

| Request | Input, in order | Question | Answer |
| --- | --- | --- | --- |
| Two per reading, one per option order | Instruction text (pictures not shown); the pictures the reading was read from, as for [picture agreement](picture-agreement.md); the whole reading as the [rule check](rule-check.md) shows it | "Does the description match the pictures?", options A. Yes, B. No, then A. No, B. Yes; system message "Reply with only the letter of your answer and nothing else."; one output token, top 5 log-probabilities | Read as the participant questions are ([readouts](scoring.md#readouts)): in each order the two letters' probabilities are normalized to sum to one, then averaged over the two orders. w = P(Yes). |

| Setting | Value |
| --- | --- |
| Missing letter | A letter missing from the top 5 log-probabilities in either order leaves the reading without a result, as for the participant questions. |
| Readings checked | Every valid reading of every trial ([reading weights](reading-weights.md#weights)). |
| Requests | Two per reading. Totals per task: [requests](reading-weights.md#requests). |
| `ablations_0_3/whole_reading_match/checks.json` | Per trial, per format: each reading's P(Yes), or null with the reason. |
| `ablations_0_3/diagnostics.json` | `invalid_whole_reading_match`: one reading's question failed in transport, or a letter was missing (with the mean probability mass on the letters and the missing options per order). |
