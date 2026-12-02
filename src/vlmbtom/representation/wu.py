"""Name the Wu agent, its moves and the frame caption."""

STIMULUS = "animation"
# The agent whose intention participants rate, and its moves as the instructions list them.
AGENT = "the blue player"
MOVES = ("move up", "move down", "move left", "move right", "stay in place",
         *(f"{action} a box {direction}" for action in ("push", "pull") for direction in ("up", "down", "left", "right")))


def frames_caption(count):
    """Caption every one of the count animation frames, shown in order and labelled Frame 0 onward."""
    return f"The pictures labelled Frame 0 to Frame {count - 1} are the frames of one animation, in order."
