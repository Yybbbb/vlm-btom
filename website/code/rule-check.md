# Rule check (component 2)

Ablation `rule_check` ([reading weights](reading-weights.md#weights)), run by `run_ablations_0_3` on the main model's saved readings (`src/vlmbtom/ablations_0_3/rule_check.py`). It first asks each reading for its key steps to build each trial's environment ([environment](#environment)). Answers are stated "yes" or "no" after thinking; there is no letter-probability variant.

| Request | Input | Asked for | Valid reply |
| --- | --- | --- | --- |
| Rules, one per trial | Instruction text (pictures not shown) and the trial's environment (the reading before the agent acts, from its first reading with valid key steps; [environment](#environment)) | The task's physical rules, each a question answered "yes" when the rule is followed and "no" when it is broken, answerable from a written description. Several pictures: rules every step from one picture to the next must obey, e.g. how far something can move in one step or what nothing can pass through. One picture: rules the picture must obey, e.g. where something can be or what cannot overlap. `{"rules":["..."]}` | 1–10 distinct nonempty texts |
| Check, one per reading | Text only, no instruction text: the whole reading (each object with its cue, the frame, every entry with its value and definition, as the key-step request shows it; not the situation texts without hindsight) and the numbered rules | Several pictures: every rule for every step from picture t to t + 1, `{"steps":[{"from":0,"to":1,"answers":["..."]}]}`. One picture (egg hunt, pirates): every rule once, `{"answers":["..."]}`. A value given as undetermined breaks no rule. | One item per step, in order, with its `from` and `to`; one answer per rule, exactly `yes` or `no` |

| Setting | Value |
| --- | --- |
| Thinking | Both requests: budget 8,000 (`RULE_CHECK_THINKING_BUDGET`), `max_tokens` 8,256 (budget + 256), so the reply has room for 8,256 tokens ([requests](reading-weights.md#requests)). The largest reply, `baker1`'s 32 steps × 10 rules, is 3,416 JSON characters, about 1,900 tokens. JSON reply; one correction for an invalid reply, as for the key steps. A transport failure gets no correction. |
| Readings checked | Every valid reading of a trial with an environment ([reading weights](reading-weights.md#weights)). |
| Requests per trial | One key-step request per reading, then 1 + number of readings (at most 15 + 1 + 15), each with at most one correction. A trial without an environment gets no rules or check requests. Totals per task: [requests](reading-weights.md#requests). |
| `ablations_0_3/rule_check/checks.json` | Per trial: the rules, or null with the reason; per format, each reading's answers, v and n, or the reason it has none. |
| `ablations_0_3/rule_check/environments.json` | Each trial's environment, or null. |
| `ablations_0_3/diagnostics.json` | `no_environment` (no reading with valid key steps), `no_rules` (trial without an environment, or rules reply invalid after its correction or failed in transport) and `invalid_rule_check` (one reading's check). |

## Environment {#environment}

| Step | Rule |
| --- | --- |
| Key steps, one per reading | One text-only thinking request (budget 3,000, `max_tokens` 3,256, one correction; `ablations_0_3/key_steps.py`): instruction text (pictures not shown), the reading, the task's moves and the picture numbering. Reply: at most three steps (one, in picture 0, for a single-picture task), each the picture in which the move first shows, the move made and the other moves possible then, all from the task's list; and `reveals_action`, the objects and entries whose cue, definition or value shows a move or what it changed. Names must exist in the format. |
| Environment | From the trial's first reading with a valid key-step reply, in the order everything, predicates, scene_graph, positions, grid: the reading before the agent acts (`situation.environment`), without the objects and entries its reply names in `reveals_action`. A trial with no such reading has no environment. |
