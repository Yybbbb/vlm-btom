"""The thinking switch, after the component ablations: the main model (thinking on) against the main model run with
the global switch off. Every VLM request changes together (components 0, 1, 4, 5, the state scores and 6, and the
sampling settings that follow the switch), so the difference is the whole model's, not one component's. Both main
models are already run: the off one is read, read-only, from outputs/models/<model>/<task>/mental_states/ and checked
to reproduce as the on one is. No requests.
"""
from vlmbtom.config import OUTPUT_ROOT

from . import saved

ROW = "thinking_off"


def thinking_off(main, failures, client=None, indices=None):
    """Return the main model's row with thinking off (one answer dict or None per trial) and no outputs."""
    folder = OUTPUT_ROOT / "models" / main.folder.parent.name.removesuffix("-thinking") / main.task
    off = saved.load(main.task, folder)
    if off.ids != main.ids:
        raise ValueError(f"The two main models of {main.task} are not over the same trials")
    return off.rows, {}
