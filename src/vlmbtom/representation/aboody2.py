"""Name the pirates, their choice and the picture caption."""

STIMULUS = "picture"
# The agents and the choice the instructions give them.
AGENT = "the pirates"
MOVES = ("sail to the map on the green square, then to the beach", "sail straight to the beach without the map")


def frames_caption(count):
    """Return the caption for count images. Raise ValueError unless count is one."""
    if count != 1:
        raise ValueError("expected one displayed picture for this trial")
    return "The picture labelled Frame 0 is the picture participants saw."
