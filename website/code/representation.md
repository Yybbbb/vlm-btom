# Representation

| Module | Contents |
| --- | --- |
| `format_choice/` | Components 0–1: format proposals (`proposer.py`), readings and their checks (`comparison.py`), a reading as it stood before the agent acted (`situation.py`) and the optional token budget (`budget.py`). [Choosing the representation](format-choice.md) |
| `choice.py` | The [rating-agreement choice](format-choice.md#rating-agreement), an ablation of component 0's value score. |
| `wu.py`, `aboody1.py`, `aboody2.py`, `baker1.py`, `baker2.py` | Per task: the stimulus noun and frame caption, and the agent and its moves for the key steps (none for `baker2`). |
