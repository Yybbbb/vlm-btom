"""Render the parts of a reading shown before a step, kept by entry kind; they can still carry hindsight.

The texts give object names, the frame's geometry, and entry names, kinds and values.
They leave out recognition cues, entry definitions and the frame's description, which the format's
author wrote after seeing the whole trial, and every object or entry named in revealing (the names
the key-step reply gave as showing the agent's action), whatever its kind.

Of the other entries they keep only
- series, cut at the step: an entry recorded per picture (a list of items, or undetermined) or, in a
  trial of several pictures, a collection with one item per picture;
- entries without an actor holding a position or segment, or a collection of them (a layout such as
  walls), shown whole.
Every other entry is left out: a single number, boolean, enum or relation, a collection of other
items, and an entry with an actor that is not a series. Facts from before the action that are not
positions or segments (which truck is in which spot) are left out with them: a loss by design, not a
leak. A per-picture entry holding one item of its kind (a reply of one item, kept for a trial of one
picture) is not a series: it is kept or left out as a single value of that kind.

Known open gap, not fixed: entries are kept by kind, not by the time they describe.
- A kept position or segment can be where an agent ended up or its whole path, recorded as one value
  without an actor (wu1 red_final_cell, blue_final_cell; baker1 harold_end, harold_path; aboody1
  arrow_segment, arrow_tip; aboody2 route, ship_end).
- A series recorded as changes between pictures (a box's move per picture) is cut at the step but can
  still hold the change that shows the scored move.
The only guard is revealing, which the VLM writes and can miss. The texts' opening lines ("These
entries describe the ... before ... acts", "... up to picture ...") are therefore not guaranteed.
"""
import json

from .comparison import valid_item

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


def is_series(entry, value, pictures):
    """Return whether an entry's value counts as per picture: recorded per picture and not itself one
    determined item of its item kind, or, in a trial of several pictures, a collection with one item per
    picture."""
    if entry["kind"] == "per_picture":
        return value is None or not valid_item(value, entry["item_kind"], entry)
    return pictures > 1 and entry["kind"] == "collection" and isinstance(value, list) and len(value) == pictures


def _values(record, candidate, revealing, pictures):
    """Yield each kept entry with its whole value and whether it is a series over the pictures.

    Kept: series, and entries without an actor whose value or items are positions or segments; never
    an entry named in revealing.
    """
    for entry in candidate["entries"]:
        if entry["name"] in revealing:
            continue
        value = record[entry["name"]]
        series = is_series(entry, value, pictures)
        if series or ("actor" not in entry and entry.get("item_kind", entry["kind"]) in GEOMETRY):
            yield entry, value, series


def environment(record, candidate, stimulus, agent, revealing=(), pictures=1):
    """Render object names, frame and the kept entries without an actor, for the text before the agent acts.

    A series shows only its value at the first picture, or undetermined when it has none. The opening
    line says the entries describe the stimulus before agent acts; a kept entry can still carry
    hindsight (module docstring).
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
