"""Sample picture readings and check their structure; for the rating-agreement choice, rate each valid text."""
from collections import Counter
import json
import math
from statistics import mean

from ...readouts import forced_choice
from ...readouts.inputs import with_question
from ...vlm.client import MAX_OUTPUT_TOKENS, TransportFailure, join, ordered_map
from .proposer import SEQUENCES, require


READINGS_PER_FORM = 3
READING_ATTEMPTS = 2


def number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def position(value):
    return isinstance(value, list) and len(value) == 2 and all(map(number, value))


def valid_item(value, kind, entry):
    if value is None:
        return True
    if kind == "position":
        return position(value)
    if kind == "segment":
        return isinstance(value, list) and len(value) == 2 and all(map(position, value))
    if kind == "number":
        return number(value)
    if kind == "boolean":
        return type(value) is bool
    if kind == "relation":
        return isinstance(value, list) and len(value) == 3 and all(isinstance(v, str) and v.strip() for v in value)
    return value in entry["choices"]


def observed(value):
    return any(map(observed, value)) if isinstance(value, list) and value else value is not None


def item_fault(item, kind, entry, candidate):
    """Return why item (not None) cannot be one item of kind for entry in candidate's frame, or None if it can."""
    if not valid_item(item, kind, entry):
        return "invalid_" + kind
    if kind in ("position", "segment") and "frame" in candidate:
        frame = candidate["frame"]
        inclusive = frame["unit"] == "fraction" or entry.get("coordinates", frame.get("coordinates")) == "boundary"
        for point in item if kind == "segment" else [item]:
            if any(v < 0 or (v > end if inclusive else v >= end) for v, end in zip(point, frame["extent"], strict=True)):
                return "outside_extent"
            if frame["unit"] != "fraction" and any(v != int(v) for v in point):
                return "non_integer_index"
    return None


def evidence(value):
    """Return value as a diagnostic records it: itself if it is valid JSON, else its repr."""
    try:
        json.dumps(value, allow_nan=False)
        return value
    except ValueError:
        return repr(value)


def validate(record, candidate, count, diagnostics):
    """Keep well-typed siblings and the actual shape, marking individual bad items unknown.

    A per_picture value without one item for each of the count displayed pictures (a list of another length, or a
    single item when count > 1) is undetermined as a whole (reason wrong_length).
    """
    require(isinstance(record, dict), "expected a JSON object of read values")
    entries = candidate["entries"]
    expected = {e["name"] for e in entries}
    for key in sorted(record.keys() - expected):
        diagnostics.append(dict(kind="extra_key", entry=key))
    result = {}
    for entry in entries:
        name, declared = entry["name"], entry["kind"]
        sequence = declared in SEQUENCES
        kind = entry["item_kind"] if sequence else declared
        value = record.get(name)
        if value is None:
            reason = "reported_null" if name in record else "missing_key"
            diagnostics.append(dict(kind="undetermined_value", entry=name, reason=reason))
            result[name] = None
            continue
        # A malformed single point/segment is one bad item. A sequence with one
        # malformed member still has its other members.
        scalar = valid_item(value, kind, entry)
        many = isinstance(value, list) and not scalar and (
            sequence or not value or any(valid_item(v, kind, entry) for v in value))
        # A single item passes this check only with at most one picture (count 0 or 1).
        if declared == "per_picture" and (many or count > 1):
            length = len(value) if many else 1
            if length != count:
                diagnostics.append(dict(kind="undetermined_value", entry=name, reason="wrong_length", length=length,
                                        expected=count, value=evidence(value)))
                result[name] = None
                continue
        values = value if many else [value]
        actual = "single"
        if many:
            actual = "per_picture" if len(values) == count and declared != "collection" else "collection"
        if actual != (declared if sequence else "single"):
            diagnostics.append(dict(kind="shape_mismatch", entry=name, declared=declared if sequence else "single", returned=actual))
        checked = []
        for i, item in enumerate(values):
            reason = "reported_null" if item is None else item_fault(item, kind, entry, candidate)
            if reason:
                diagnostics.append(dict(kind="undetermined_value", entry=name, item=i, reason=reason,
                                        value=evidence(item)))
            checked.append(None if reason else item)
        result[name] = checked if many else checked[0]
    return result


def recorded_length(entry, value):
    """Return how many items a validated value of a collection entry holds: those of a list of items, one for a single
    item, none for an undetermined value."""
    if value is None:
        return 0
    return len(value) if isinstance(value, list) and not valid_item(value, entry["item_kind"], entry) else 1


def undetermined_slots(notes, candidate, count, lengths):
    """Return how many slots of one reply are undetermined, from its diagnostics notes (validate) for a format candidate
    and count displayed pictures.

    An undetermined item, in a series or as a single value, is one slot; an undetermined or missing per_picture value
    is count slots; an undetermined or missing collection is as many slots as the most items any reply of the same
    sample holds for it (lengths, by entry name), and at least one: the fewest it can have.
    """
    kinds = {entry["name"]: entry["kind"] for entry in candidate["entries"]}
    slots = 0
    for note in notes:
        if note["kind"] != "undetermined_value":
            continue
        if "item" in note:
            slots += 1
        elif kinds[note["entry"]] == "per_picture":
            slots += count
        elif kinds[note["entry"]] == "collection":
            slots += max(1, lengths[note["entry"]])
        else:
            slots += 1
    return slots


def render(record, candidate, stimulus):
    lines = [f"These entries describe one {stimulus}:"]
    for obj in candidate.get("objects", []):
        lines.append(f"{obj['name']}: {obj['recognition']}")
    if "frame" in candidate:
        lines.append("Coordinate frame: " + json.dumps(candidate["frame"], ensure_ascii=False))
    for e in candidate["entries"]:
        value = record[e["name"]]
        display = "undetermined" if value is None else json.dumps(value, ensure_ascii=False)
        source = f" [action of {e['actor']}]" if "actor" in e else ""
        if "coordinates" in e:
            source += f" [coordinates: {e['coordinates']}]"
        lines.append(f"{e['name']} = {display} ({e['definition']}){source}")
    return "\n".join(lines)


def item_hint(entry):
    """Return the placeholder for one item of entry in a reply template."""
    kind = entry["item_kind"] if entry["kind"] in SEQUENCES else entry["kind"]
    if kind == "enum":
        return "replace with one of " + json.dumps(entry["choices"])
    return {"number": 0, "boolean": False, "position": [0, 0], "segment": [[0, 0], [0, 0]],
            "relation": ["subject", "relation", "object"]}[kind]


def reading_request(candidate, count, caption=None, question_picture=False):
    """Build the reading request text for count displayed frames, after the caption that names the pictures.

    With question_picture, the picture participants saw next to the questions is shown too and is not counted.
    """
    entries = candidate["entries"]
    description = candidate
    template = {}
    for entry in entries:
        declared = entry["kind"]
        hint = item_hint(entry)
        size = count if declared == "per_picture" else 1
        template[entry["name"]] = [hint] * size if declared in SEQUENCES else hint
    opening = caption + "\n\n" if caption else ""
    shown = f" The question picture is not one of the {count} displayed pictures." if question_picture else ""
    prompt = (opening + f"Read the supplied stimulus ({count} displayed picture(s)) into this description.{shown}\n"
              + json.dumps(description) + "\nReturn the template keys with observed values. "
              "Use one item per displayed picture for an entry of kind per_picture. For collection return the observed "
              "items in the defined order, or [] for an empty collection. Apply the declared frame and "
              "coordinate convention to positions and segment endpoints. Preserve observed cardinality. "
              "Use null for an undetermined observation. Return only the filled JSON template.\n" + json.dumps(template))
    return prompt


def series(client, candidates, stimuli, trials, reading_prefix, stimulus, k, rating=None, *, position):
    """Read k readings per trial (0 to k - 1). stimuli holds each trial's labelled pictures (inputs.Stimulus).

    A reading request carries reading_prefix (the instruction text), the trial's pictures and the format; attempt a
    of reading r is the stage "format_reading" at position (task and format) with the trial, reading r and attempt a,
    sent with seed r (every attempt of the reading), as the main model samples its readings with seeds 0 to k - 1.
    rating, for the rating-agreement format choice only, is (prefix, questions): each valid reading's text
    is then rated on the participant questions after prefix (the instructions with their pictures), with
    the question picture where there is one, as the stage "reading_rating" with the trial and reading.

    A sample keeps, of its replies with an observed value, the one with the fewest undetermined slots
    (undetermined_slots; a later reply wins a tie). A transport failure leaves the sample without a reading; it is not
    shown to the model as a fault. Return the rows (trial id and its readings) and the issues by trial.
    """
    def sample(job):
        index, reading = job
        where = dict(position, trial=trials[index]["id"], reading=reading)
        candidate = candidates[index]
        shown = stimuli[index]
        count = shown.frame_count
        text = reading_request(candidate, count, shown.caption, bool(shown.question_parts))
        prompt = join(reading_prefix, shown.parts, text)
        diagnostics = []
        faults = []
        params = dict(max_tokens=MAX_OUTPUT_TOKENS)
        validated = []
        for attempt in range(1, READING_ATTEMPTS + 1):
            notes = []
            try:
                record = validate(client.json(prompt, position=dict(where, stage="format_reading", attempt=attempt),
                                              seed=reading, **params), candidate, count, notes)
                validated.append((attempt, record, notes))
                has_observation = any(map(observed, record.values()))
                problems = [n for n in notes if n["kind"] == "extra_key" or
                            n["kind"] == "undetermined_value" and n["reason"] != "reported_null"]
                if not has_observation:
                    # Values undetermined for another reason than a reported null are named, to be corrected.
                    fault = "every read value is undetermined" + (": " + json.dumps(problems) if problems else "")
                elif problems:
                    fault = json.dumps(problems)
                else:
                    fault = None
            except ValueError as error:
                fault = str(error)
            except TransportFailure as error:
                # A transport failure is no fault of a reply, so no correction is requested.
                faults.append(f"transport failure: {error}")
                break
            diagnostics.extend(dict(n, attempt=attempt) for n in notes)
            if not fault:
                break
            faults.append(fault)
            prompt = join(prompt, "\nRevise the reading using the supplied stimulus and template. Return the complete JSON object. Fault: " + fault)
        kept = [reply for reply in validated if any(map(observed, reply[1].values()))]
        if not kept:
            return dict(faults=faults, record=None, diagnostics=diagnostics)
        lengths = {entry["name"]: max(recorded_length(entry, values[entry["name"]]) for _, values, _ in validated)
                   for entry in candidate["entries"] if entry["kind"] == "collection"}
        # The reply with the fewest undetermined slots; a later reply wins a tie.
        selected_attempt, best, _ = min(kept, key=lambda reply: (undetermined_slots(reply[2], candidate, count, lengths),
                                                                 -reply[0]))
        text = render(best, candidate, stimulus)
        result = dict(faults=faults, selected_attempt=selected_attempt, record=best, text=text,
                      diagnostics=diagnostics)
        if rating is not None:
            prefix, questions = rating
            issues = []
            result.update(rating=forced_choice.rate(client, prefix, *with_question(shown, text), questions, issues,
                                                    dict(where, stage="reading_rating")),
                          issues=issues)
        return result

    jobs = [(i, reading) for i, candidate in enumerate(candidates) if candidate for reading in range(k)]
    samples = dict(zip(jobs, ordered_map(client, sample, jobs), strict=True))
    rows, failures = [], []
    for i, trial in enumerate(trials):
        readings = [samples[i, reading] for reading in range(k)] if candidates[i] else []
        rows.append(dict(id=trial["id"], readings=readings))
        issues = [issue for s in readings for issue in s.get("issues", [])]
        issues.extend(dict(kind="dropped_reading", reading=reading, reason=s["faults"])
                      for reading, s in enumerate(readings) if s["record"] is None)
        failures.extend(dict(issue, trial=trial["id"]) for issue in issues)
    return rows, failures


def mean_rating(row):
    """Average each tag over the rated valid readings of one trial row that answered it.

    Return None when the row has no valid reading; a tag no reading answered stays missing (None).
    """
    ratings = [s["rating"] for s in row["readings"] if s["record"] is not None]
    if not ratings:
        return None
    result = {}
    for tag in ratings[0]:
        values = [rating[tag] for rating in ratings if rating[tag] is not None]
        result[tag] = mean(values) if values else None
    return result


def quality(candidates, rows):
    """Count scheduled samples and compare named entries where a schema exists."""
    requested = repeated = dropped = 0
    agreement = {}
    for candidate, row in zip(candidates, rows, strict=True):
        samples = row["readings"]
        requested += len(samples)
        repeated += sum(bool(sample["faults"]) for sample in samples)
        records = [sample["record"] for sample in samples if sample["record"] is not None]
        dropped += len(samples) - len(records)
        if candidate is None or len(samples) < 2:
            continue
        for entry in candidate["entries"]:
            name = entry["name"]
            counts = agreement.setdefault(name, dict(identical=0, trials=0))
            counts["trials"] += 1
            if len(records) == len(samples) and all(r[name] == records[0][name] for r in records):
                counts["identical"] += 1
    return dict(requested=requested, repeated=repeated, dropped=dropped, agreement=agreement)


def coverage(proposals, rows, candidates):
    """Count final losses separately from repaired faults. Units are members, items and evaluations."""
    removed = {"entries": Counter(), "objects": Counter(), "frame": Counter()}
    unavailable = Counter()
    ignored_fields = Counter()
    values = Counter()
    for info, row, candidate in zip(proposals, rows, candidates, strict=True):
        ignored_fields.update(r["key"] for r in info.get("ignored_fields", []))
        chosen = info["selected_attempt"]
        details = info["attempts"][chosen if chosen is not None else -1]
        if candidate is None:
            unavailable[details["reason"]] += 1
        for member in details["removed"]:
            removed[member["section"]][member["reason"]] += 1
        for sample in row["readings"]:
            record = sample["record"]
            if record is None:
                continue
            for note in sample["diagnostics"]:
                if note["kind"] == "undetermined_value" and note["attempt"] == sample["selected_attempt"]:
                    values[note["reason"]] += 1
    return dict(usable_schemas=sum(c is not None for c in candidates), unavailable=unavailable, removed=removed,
                ignored_fields=ignored_fields, undetermined_values=values)
