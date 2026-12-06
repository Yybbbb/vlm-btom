# Rule check (component 2)

Ablation `rule_check` ([reading weights](reading-weights.md#weights)). Runs in `infer_mental_states` after the likelihood requests; it first asks each reading for its key steps to build each trial's environment ([ablations](bayesian-inference.md#ablations)). Answers are stated "yes" or "no" after thinking; there is no letter-probability variant.

| Request | Input | Asked for | Valid reply |
| --- | --- | --- | --- |
| Rules, one per trial | Instruction text (pictures not shown) and the trial's environment (the reading before the agent acts, from its first reading with valid key steps; [ablations](bayesian-inference.md#ablations)) | The task's physical rules, each a question answered "yes" when the rule is followed and "no" when it is broken, answerable from a written description. Several pictures: rules every step from one picture to the next must obey, e.g. how far something can move in one step or what nothing can pass through. One picture: rules the picture must obey, e.g. where something can be or what cannot overlap. `{"rules":["..."]}` | 1–10 distinct nonempty texts |
| Check, one per reading | Text only, no instruction text: the whole reading (each object with its cue, the frame, every entry with its value and definition, as the key-step request shows it; not the situation texts without hindsight) and the numbered rules | Several pictures: every rule for every step from picture t to t + 1, `{"steps":[{"from":0,"to":1,"answers":["..."]}]}`. One picture (egg hunt, pirates): every rule once, `{"answers":["..."]}`. A value given as undetermined breaks no rule. | One item per step, in order, with its `from` and `to`; one answer per rule, exactly `yes` or `no` |

| Setting | Value |
| --- | --- |
| Thinking | Both requests: budget 8,000 (`RULE_CHECK_THINKING_BUDGET`), `max_tokens` 8,256 (budget + 256), so the reply has room for 8,256 tokens ([requests](reading-weights.md#requests)). The largest reply, `baker1`'s 32 steps × 10 rules, is 3,416 JSON characters, about 1,900 tokens. JSON reply; one correction for an invalid reply, as for the key steps. A transport failure gets no correction. |
| Readings checked | Every valid reading of a trial with an environment ([reading weights](reading-weights.md#weights)). |
| Requests per trial | 1 + number of readings (at most 1 + 15), each with at most one correction. A trial without an environment gets none. Totals per task: [requests](reading-weights.md#requests). |
| `mental_states/rule_check.json` | Per trial: the rules, or null with the reason; per format, each reading's answers, v and n, or the reason it has none. |
| `diagnostics.json` | `no_rules` (trial without an environment, or rules reply invalid after its correction or failed in transport) and `invalid_rule_check` (one reading's check). |
