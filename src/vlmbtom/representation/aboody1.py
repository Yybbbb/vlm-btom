"""Name the egg-hunt agent, her choice and the picture caption."""

STIMULUS = "picture"
# The agent and the choice the instructions give her.
AGENT = "Sarah"
MOVES = ("search the field on the left", "search the field on the right")


def frames_caption(count):
    """Return the caption for count images. Raise ValueError unless count is one."""
    if count != 1:
        raise ValueError("expected one displayed picture for this trial")
    return "The picture labelled Frame 0 is the picture participants saw."
