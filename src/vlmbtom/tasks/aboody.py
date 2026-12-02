"""Access the converted Aboody experiments."""
import json
import re
from ..config import TASK_ROOT

LEFT_INNER_X = 303
RIGHT_INNER_X = 448
CELL_PITCH = 11.2
FIELD_WIDTH = 25
FIELD_HEIGHT = 19
ENTRANCE_NODE = 1
ENTRANCE = (ENTRANCE_NODE, 0, 0)


def labels(prompt, minimum, maximum):
    """Extract the two endpoint labels from a question and its numeric limits."""
    def extract(value):
        match = re.search(rf"(?<!\d){value}\s*\(([^()]*)\)", prompt)
        if not match:
            raise ValueError(f"Missing endpoint label for {value}")
        return match[1]
    return extract(minimum), extract(maximum)


def _read(task):
    if task not in ("aboody1", "aboody2"):
        raise ValueError(f"Unknown task {task}")
    return json.loads((TASK_ROOT / task / "data.json").read_text())


def load(task):
    """Return task metadata and every trial record."""
    data = _read(task)
    return dict(data["metadata"], trials=[r["trial"] for r in data["records"]])


def human(task):
    """Return participant IDs and question ratings for every trial."""
    data = _read(task)
    return dict(participants=data["participants"], ratings={r["trial"]["id"]: r["ratings"] for r in data["records"]})


def align_egg_record(record, osf_ratings):
    """Orient a converted record in place using both participant vectors and flag the result."""
    left, right = "left_knowledge", "right_knowledge"
    ratings = record["ratings"]
    mirrored = ratings[left] == osf_ratings[right] and ratings[right] == osf_ratings[left]
    trial = record["trial"]
    trial["osf_scene_mirrored"] = mirrored
    if mirrored:
        scene = trial["truth"]
        scene["left"], scene["right"] = scene["right"], scene["left"]
        scene["choice"] = {"left": "right", "right": "left"}[scene["choice"]]


def pirate_picture(reading, axes, *, fetched_map=None):
    """Return reading's cells on grid axes with the requested route.

    Supply the authors' binary choice as fetched_map for task truth.
    Reader conversions omit fetched_map to preserve the route in reading."""
    from ..scene_reading.aboody2.scene import invalid

    reason = invalid(reading, axes)
    if reason:
        raise ValueError(reason)
    if fetched_map is None:
        fetched_map = reading["via_map"]
    elif fetched_map not in (0, 1):
        raise ValueError("expected binary fetched_map")
    xs, ys = axes
    beach = reading["beach"]
    return dict(width=len(xs) - 1, height=len(ys) - 1,
                land=[cell for cell in reading["island"] if cell != beach],
                beach=beach, ship=reading["ship"], map=reading["map"],
                fetched_map=bool(fetched_map))
