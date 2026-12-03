"""Read numbered pirate regions and check the resulting scene against the picture."""

from PIL import Image

from vlmbtom.tasks.aboody import load

from ..records import no_context as context
from ..sampling import proposals
from . import evaluation, grid, numbered, pixel_check, reader, render, scene


ARM = "numbered_candidates"
# Authored quantities in the order used by the accuracy record.
AUTHORED_QUANTITY_FIELDS = ("island size", "island travel cost", "map travel cost", "choice")


def read_trial(client, images, directory, _context, position):
    """Annotate the sea picture, score replies and record the consensus and pixel reference.

    The replies are the stage "region_reading" at position (task and trial)."""
    path = images[0]
    with Image.open(path) as source:
        image = source.convert("RGB")
    axes = grid.boundaries(image)
    reference = pixel_check.measure(image, axes)
    reconstruction = render.Reconstruction(image, axes)
    shown = directory / (path.stem + "-numbered.png")
    annotated, regions = numbered.display(image, axes)
    annotated.save(shown)
    replies = list(proposals(client, shown, numbered.PROMPT, dict(position, stage="region_reading")))
    candidates, (reading, audit) = reader.select(replies, reconstruction, regions)
    worst_error = max((c["error"] for c in candidates if not c["reasons"]), default=None)
    error = reconstruction.error(reading) if reading is not None else None
    return dict(candidates=candidates, selection=None, grid=axes, reference=reference, scene=reading,
                failure=audit["failure"], best_error=audit["minimum"], worst_error=worst_error,
                error=error, selection_audit=audit, objects=regions)


def accuracy(truth, record):
    """Return authored quantities and agreement with the independent pixel reading. Missing fields raise KeyError."""
    reference = record["reference"]
    scores = [evaluation.compare(c["scene"], reference) if not c["reasons"] else None
              for c in record["candidates"]]
    distances = [score["distance"] for score in scores if score is not None]
    kept = evaluation.compare(record["scene"], reference) if record["scene"] else None
    return dict(model=[truth[k] for k in AUTHORED_QUANTITY_FIELDS],
                accuracy=kept, reference_quantities=scene.quantities(reference),
                best_by_picture=kept["distance"] == min(distances) if kept else None, candidate_accuracy=scores)
