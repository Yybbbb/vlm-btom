"""Name the food-truck student, his moves and the frame caption."""

STIMULUS = "animation"
# The student the questions name, and the steps of his walk and his meal as the instructions show them.
AGENT = "Harold"
MOVES = ("walk up", "walk down", "walk left", "walk right", "stay in place", "eat at the truck in this spot")
# The kinds of MOVES for the two-stage likelihood ablation (likelihood_by_move_kind), each shown by its label, which
# repeats the wording of MOVES.
MOVE_KINDS = {
    "walk up, down, left or right": ("walk up", "walk down", "walk left", "walk right"),
    "stay in place": ("stay in place",),
    "eat at the truck in this spot": ("eat at the truck in this spot",),
}


def frames_caption(count):
    """Return a caption for all count animation pictures in temporal order, labelled Frame 0 onward."""
    return f"The pictures labelled Frame 0 to Frame {count - 1} are the frames of one animation, in order."
