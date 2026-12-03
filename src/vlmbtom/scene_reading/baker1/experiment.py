"""Read campus animation trials and evaluate the saved scenes."""

from .evaluation import assess as accuracy
from .reader import read
from vlmbtom.tasks.baker import load

from ..records import no_context as context


ARM = "candidate_crops"


def read_trial(client, images, directory, _context, position):
    """Read object crops and track the student across the ordered campus frames, asking at position (task and trial)."""
    return read(client, images, directory, position)
