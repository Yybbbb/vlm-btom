# Model-written measurements

| Step | Inputs and computation |
| --- | --- |
| Propose | The model reads the instructions, questions, scale and task-specific Python interface. Each list gives the name, meaning and computation for up to eight scalars. Seeds 0–4 use temperatures 0, 0.7, 0.7, 0.7 and 0.7. |
| Implement | Generate one function per definition at seed and temperature zero. The thinking budget and initial output limit are both 8,000 tokens for lists and 2,500 for functions. |
| Finalize and repair | A truncated or invalid JSON reply gets one non-thinking finalization from its notes, capped at 2,500 tokens for lists or 1,500 for functions. Each function has up to three attempts. Repairs include previous code and the validation error. |
| Validate and execute | A child process checks the function on development scenes with five seconds per scene. Imports may use math, itertools and collections. Defined returns must be uniformly numeric or boolean. Some returns may be None. At least one must be defined. Evaluation runs the accepted function independently per scene. |
| Rate | Forced choice reads the names, values and meanings. Average usable proposal ratings per trial and question, recording omissions. Development-fit selection is reported separately. Wu 2 uses Wu 1 proposals. |

## Wu 1 / Wu 2

| Class | Readable attributes | Callable methods |
| --- | --- | --- |
| World | `width`, `height`, `n_frames`, `star`, `red`, `blue`, `boxes`, `held`, `walls`, `time_left`, `result` | `neighbors(cell, blocked=())`, `shortest_path(start, target, blocked=())`, `distance(start, target, blocked=())` |

## Aboody 1

| Class | Readable attributes | Callable methods |
| --- | --- | --- |
| World | `left`, `right`, `chosen` | `distance(a, b)` |
| Field | `entrance`, `eggs`, `prize` | — |

## Aboody 2

| Class | Readable attributes | Callable methods |
| --- | --- | --- |
| World | `width`, `height`, `land`, `beach`, `ship`, `map`, `fetched_map` | `distance(a, b)` |

## Baker 1

| Class | Readable attributes | Callable methods |
| --- | --- | --- |
| World | `width`, `height`, `buildings`, `spots`, `trucks`, `path`, `eating` | `sees(t, cell)`, `distance(start, target)` |

## Baker 2

| Class | Readable attributes | Callable methods |
| --- | --- | --- |
| World | `cells`, `entrance`, `spots`, `path`, `all_carts_open` | `sees(start, cell)`, `distance(start, target)` |
