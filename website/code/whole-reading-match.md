# Whole-reading match (the A/B check)

Ablation `whole_reading_match` ([reading weights](reading-weights.md#weights)). Runs in `infer_mental_states` after the likelihood requests (after the rule check and picture agreement and before the predictive checks, when they are on). One option question per reading, thinking off.

| Request | Input, in order | Question | Answer |
| --- | --- | --- | --- |
| Two per reading, one per option order | Instruction text (pictures not shown); the pictures the reading was read from, as for [picture agreement](picture-agreement.md); the whole reading as the [rule check](rule-check.md) shows it | "Does the description match the pictures?", options A. Yes, B. No, then A. No, B. Yes; system message "Reply with only the letter of your answer and nothing else."; one output token, top 5 log-probabilities | Read as the participant questions are ([readouts](scoring.md#readouts)): in each order the two letters' probabilities are normalized to sum to one, then averaged over the two orders. w = P(Yes). |

| Setting | Value |
| --- | --- |
| Missing letter | A letter missing from the top 5 log-probabilities in either order leaves the reading without a result, as for the participant questions. |
| Readings checked | Every valid reading of a trial with an environment ([reading weights](reading-weights.md#weights)). |
| Requests | Two per reading. Totals per task: [requests](reading-weights.md#requests). |
| `mental_states/whole_reading_match.json` | Per trial, per format: each reading's P(Yes), or null with the reason. |
| `diagnostics.json` | `invalid_whole_reading_match`: one reading's question failed in transport, or a letter was missing (with the mean probability mass on the letters and the missing options per order). |
