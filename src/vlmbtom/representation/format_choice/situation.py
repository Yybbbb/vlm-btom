"""Render a reading as it stood before the agent acted: only what existed before the step.

The texts give object names, the frame's geometry, and entry names, kinds and values up to the step.
They leave out recognition cues, entry definitions and the frame's description, which the format's
author wrote after seeing the whole trial, and every object or entry named in revealing (the names
the key-step reply gave as showing the agent's action), whatever its kind.

In a trial of several pictures, a series is an entry recorded per picture or a collection with one
item per picture; it is cut at the step. Any other collection cannot be placed in time: one of
positions or segments (a layout such as walls) is kept, any other (states, counts or labels over
the animation) is left out.
"""
import json

FRAME_FIELDS = ("unit", "origin", "x_axis", "y_axis", "extent", "coordinates")
GEOMETRY = ("position", "segment")


def _layout(candidate, revealing):
    names = [obj["name"] for obj in candidate.get("objects", []) if obj["name"] not in revealing]
    lines = ["Objects: " + ", ".join(names)] if names else []
    if "frame" in candidate:
        frame = {field: candidate["frame"][field] for field in FRAME_FIELDS if field in candidate["frame"]}
        lines.append("Coordinate frame: " + json.dumps(frame, ensure_ascii=False))
    return lines


def _entry(entry, value):
    display = "undetermined" if value is None else json.dumps(value, ensure_ascii=False)
    kind = f"{entry['kind']} {entry['item_kind']}" if "item_kind" in entry else entry["kind"]
    tags = f" [action of {entry['actor']}]" if "actor" in entry else ""
    if "coordinates" in entry:
        tags += f" [coordinates: {entry['coordinates']}]"
    return f"{entry['name']} ({kind}) = {display}{tags}"


def _values(record, candidate, revealing, pictures):
    """Yield each shown entry with its whole value and whether it is a series over the pictures.

    Entries named in revealing are left out; so are entries with an actor that are not series, and,
    with several pictures, collections that are neither series nor geometry.
    """
    for entry in candidate["entries"]:
        if entry["name"] in revealing:
            continue
        value = record[entry["name"]]
        series = entry["kind"] == "per_picture" or (
            pictures > 1 and entry["kind"] == "collection" and isinstance(value, list) and len(value) == pictures)
        if not series and ("actor" in entry or (pictures > 1 and entry["kind"] == "collection"
                                                and entry["item_kind"] not in GEOMETRY)):
            continue
        yield entry, value, series


def environment(record, candidate, stimulus, agent, revealing=(), pictures=1):
    """Render object names, frame and the entries without an actor, as they were before the agent acted.

    A series shows only its value at the first picture; a per_picture value that is not a list
    cannot be placed in time and shows as undetermined.
    """
    lines = [f"These entries describe the {stimulus} before {agent} acts. "
             "Entries recorded per picture give the first picture only:", *_layout(candidate, revealing)]
    for entry, value, series in _values(record, candidate, revealing, pictures):
        if "actor" in entry:
            continue
        if series:
            value = value[0] if isinstance(value, list) and value else None
        lines.append(_entry(entry, value))
    return "\n".join(lines)


def before_picture(record, candidate, stimulus, picture, pictures, revealing=()):
    """Render the reading before the move first shown in picture (numbered from 0, at least 1) of pictures.

    Keep object names, frame, every series for pictures 0 to picture - 1 (the agent's own included)
    and the other entries that _values keeps.
    """
    if picture < 1:
        raise ValueError("a move is first shown in picture 1 or later")
    lines = [f"These entries describe the {stimulus} up to picture {picture - 1}, with pictures numbered from 0. "
             f"Entries recorded per picture give pictures 0 to {picture - 1} only:", *_layout(candidate, revealing)]
    for entry, value, series in _values(record, candidate, revealing, pictures):
        if series:
            value = value[:picture] if isinstance(value, list) else None
        lines.append(_entry(entry, value))
    return "\n".join(lines)
