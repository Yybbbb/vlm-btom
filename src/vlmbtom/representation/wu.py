"""Name the Wu agent, its moves and the frame caption."""

STIMULUS = "animation"
# The agent whose intention participants rate, and its moves as the instructions word them: moving, staying,
# and picking up a box, pushing or pulling it and letting go of it (the narrated example in text.js).
AGENT = "the blue player"
MOVES = ("move up", "move down", "move left", "move right", "stay in place", "pick up the box",
         *(f"{action} a box {direction}" for action in ("push", "pull") for direction in ("up", "down", "left", "right")),
         "let go of the box")
# The kinds of MOVES for the two-stage likelihood ablation (likelihood_by_move_kind), each shown by its label, which
# repeats the wording of MOVES.
MOVE_KINDS = {
    "move up, down, left or right": ("move up", "move down", "move left", "move right"),
    "stay in place": ("stay in place",),
    "push a box up, down, left or right": ("push a box up", "push a box down", "push a box left", "push a box right"),
    "pull a box up, down, left or right": ("pull a box up", "pull a box down", "pull a box left", "pull a box right"),
    "pick up the box or let go of the box": ("pick up the box", "let go of the box"),
}


def frames_caption(count):
    """Caption every one of the count animation frames, shown in order and labelled Frame 0 onward."""
    return f"The pictures labelled Frame 0 to Frame {count - 1} are the frames of one animation, in order."
