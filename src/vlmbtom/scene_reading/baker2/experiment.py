"""Collect and evaluate path refinements for food-hall pictures."""

from PIL import Image

from vlmbtom.tasks.baker import load

from .grid import labelled, locate
from .reader import read
from .refinement import refine


ARM = "cell_labels_path_refinement"
# The saved refinement identifies its source as the numbered-cell reading.
SOURCE_ARM = "cell_labels"


def fields(scene):
    """Return cells, corridor, hallways, north/west/east spots, entrance, final_cell,
    path and introductory for scene in physical coordinates. Missing fields raise KeyError."""
    coords = scene["cell_coordinates"]

    def position(cell):
        """Return the coordinate pair for cell."""
        return tuple(coords[str(cell)])

    return dict(cells=sorted(map(tuple, coords.values())), corridor=list(map(position, scene["corridor"])),
                hallways={k: list(map(position, v)) for k, v in scene["hallways"].items()},
                **{k: position(v) for k, v in scene["cart_spots"].items()},
                entrance=position(scene["entrance"]), final_cell=position(scene["final_cell"]),
                path=list(map(position, scene["path"])), introductory=scene["introductory"])


def context(data, metadata):
    """Read the availability condition from trial metadata or data instructions. Return (source, introductory).

    Unknown instructions raise ValueError. This condition sets a world field after the request.
    """
    source = "trial" if metadata.get("instructions") else "task"
    condition = metadata.get("instructions") or data["instructions"]
    if "assumed to always be open" in condition:
        return source, True
    if "could be either open or closed" in condition:
        return source, False
    raise ValueError("unknown cart availability instruction")


def read_trial(client, images, directory, context, position):
    """Label cells, read a path and refine it against the input picture, asking at position (task and trial)."""
    instruction_source, introductory = context
    path, = images
    with Image.open(path) as source:
        image = source.convert("RGB")
    marked = directory / path.name
    try:
        axes, layout = locate(image)
        with labelled(image, axes, layout["cell_coordinates"]) as overlay:
            overlay.save(marked)
    except (ValueError, OSError) as exc:
        reading = dict(scene=None, failure=str(exc))
    else:
        reading = read(client, marked, image, layout, introductory, position)
    refined = refine(image, reading)
    return dict(refined, instruction_source=instruction_source, source_arm=SOURCE_ARM)


def accuracy(truth, record):
    """Return field agreement with truth and the refined reading's reconstruction error."""
    ref = fields(truth)
    chosen = fields(record["scene"]) if record["scene"] else {}
    hits = {k: chosen.get(k) == v for k, v in ref.items()}
    return dict(fields=hits, exact=all(hits.values()), best_error=record["error"])
