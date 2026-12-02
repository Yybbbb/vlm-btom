"""Caption the food-hall picture."""

STIMULUS = "picture"


def frames_caption(count):
    """Return the caption for the food-hall picture. Raise ValueError unless count is one."""
    if count != 1:
        raise ValueError("expected one food-hall picture for this trial")
    return "The picture labelled Frame 0 is the food-hall picture."
