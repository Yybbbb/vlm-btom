"""Evaluate saved readings independently of proposal collection."""
from collections import Counter


def fields(scene):
    """Return size, buildings, parking_spots, trucks, path and eating from scene.

    Missing eating is unknown. Raise KeyError for missing required map or path data."""
    trucks = sorted((t["cuisine"], tuple(t["cell"])) for t in scene["trucks"] if t["cell"])
    return dict(size=scene["size"],
                buildings=sorted((b["origin"], b["size"]) for b in scene["buildings"]),
                parking_spots=sorted(scene["parking_spots"]), trucks=trucks,
                path=scene["path"], eating=scene.get("eating"))


def reference_fields(scene):
    """Return size, buildings, parking_spots, trucks, path and display eating for truth scene.

    Raise KeyError for missing map data and IndexError for an empty path.
    """
    reference = fields(scene)
    reference["eating"] = any(tuple(scene["path"][-1]) == cell for _, cell in reference["trucks"])
    return reference


def correct(scene, reference):
    """Compare optional scene with reference fields and return a boolean per field.

    Raise KeyError if a supplied scene lacks a required map field.
    """
    actual = fields(scene) if scene else {}
    return {key: actual.get(key) == value for key, value in reference.items()}


def rectangle(obj):
    """Return the origin and extent of obj as tuples. Raise KeyError for missing keys."""
    return tuple(obj["origin"]), tuple(obj["size"])


def assess(truth_scene, saved):
    """Return field accuracy, object counts, rejection counts and error range for saved against truth_scene.

    Missing required fields raise KeyError.
    """
    truth = reference_fields(truth_scene)
    matches = correct(saved["scene"], truth)
    valid = [c for c in saved["candidates"] if c["scene"] is not None]
    expected = Counter((tuple(o), tuple(s)) for o, s in truth["buildings"])
    expected.update((tuple(p), (1, 1)) for p in [*truth["parking_spots"], truth["path"][0]])
    found = Counter(map(rectangle, saved["objects"]))
    rejected = Counter()
    for c in saved["candidates"]:
        for reason in c["reasons"]:
            rejected[reason] += len(c["replies"])
    best_error = min((c["error"] for c in valid), default=None)
    worst_error = max((c["error"] for c in valid), default=None)
    return dict(correct=matches, exact=all(matches.values()),
                     objects_found=found.total(), objects_expected=expected.total(),
                     objects_matched=(found & expected).total(), rejected=rejected,
                     best=best_error, worst=worst_error,
                     best_by_truth=(sum(matches.values()) == max(sum(correct(c["scene"], truth).values())
                                   for c in valid)) if saved["scene"] else None,
                     finished_agrees_with_display=truth_scene["finished"] == truth["eating"])
