"""Read egg-hunt scenes from object crops and redraw the fields."""

from pathlib import Path

from PIL import Image

from vlmbtom.config import ROOT
from vlmbtom.tasks.aboody import load

from ..selection import merge, score, select
from . import crops
from .grid import locate
from .objects import assemble, detect
from .render import Reconstruction
from .scene import compare, invalid


ARM = "candidate_crops"
# The instruction image supplies the arrow stamp for reconstruction.
ARROW_TEMPLATE_FILENAME = "exp1-007.jpg"


def context(data, _metadata):
    """Return the arrow template path from the instruction images."""
    for image in data.get("instruction_images", ()):
        if Path(image).name == ARROW_TEMPLATE_FILENAME:
            path = ROOT / image
            if path.is_file():
                return path
            raise FileNotFoundError(f"Egg-field arrow template for reconstruction is missing: {path}")
    raise FileNotFoundError(
        f"Egg-field arrow template for reconstruction is missing from instruction images: {ARROW_TEMPLATE_FILENAME}"
    )


def read_trial(client, images, directory, arrow_template, position):
    """Score crop labels, select an assembled scene and refine its labels against the picture, asking at position
    (task and trial)."""
    path = images[0]
    with Image.open(path) as source:
        image = source.convert('RGB')
    axes = locate(image)
    reconstruction = Reconstruction(image, axes, arrow_template)
    objects = detect(image, axes)
    crop_directory = directory / 'object_bounds'
    crop_directory.mkdir(exist_ok=True)
    scores = crops.classify(client, path, image, axes, objects, crop_directory, position)
    replies = merge([dict(reply, seeds=[reply["seed"]]) for reply in crops.samples(scores)], "seeds")
    candidates = []
    for reply in replies:
        try:
            scene = assemble(reply['scene'], objects)
        except ValueError as exc:
            scene = None
            reasons = [str(exc)]
        else:
            reasons = invalid(scene, axes)
        candidate = dict(reply, scene=scene, reasons=reasons)
        del candidate['reason']
        candidates.append(candidate)
    score(candidates, reconstruction.error)
    index, audit = select(candidates, support_field="seeds")
    audit['changes'] = []
    scene, error = None, None
    if index is not None:
        scene, error, audit['changes'] = crops.refine(candidates[index], objects, reconstruction)
    return dict(grid=axes, prompt=crops.PROMPTS, candidates=candidates, selection=index,
                scene=scene, error=error, failure=audit['failure'], objects=objects,
                selection_audit=audit, scores=scores)


def accuracy(truth, record):
    """Return accuracy, candidate_accuracy and best_by_truth against truth for record. Missing fields raise KeyError."""
    scores = [None if c["reasons"] else compare(c["scene"], truth) for c in record["candidates"]]
    kept = record["scene"]
    index = record["selection"]
    chosen = record["candidates"][index]["scene"] if index is not None else kept
    valid = [score["distance"] for score in scores if score is not None]
    return dict(accuracy=compare(kept, truth) if kept else None, candidate_accuracy=scores,
                best_by_truth=compare(chosen, truth)["distance"] == min(valid) if chosen and valid else None)
