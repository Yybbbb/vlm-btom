"""Sample picture readings, check their structure, and rate each valid text."""
from collections import Counter
import json
import math
from statistics import mean

from ...readouts import forced_choice
from ...vlm.client import DEFAULT_TEMPERATURE, SAMPLING_TEMPERATURE, ordered_map
from . import reading
from .proposer import SEQUENCES, require


READINGS_PER_FORM = 3
THINKING_READINGS_PER_FORM = 1
MIN_READING_TOKENS = 3000
READING_BASE_TOKENS = 512
TOKENS_PER_SLOT = 16
READING_THINKING_BUDGET = 2000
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
    return value in entry["choices"]


def observed(value):
    return any(map(observed, value)) if isinstance(value, list) and value else value is not None


def validate(record, candidate, count, diagnostics):
    """Keep well-typed siblings and the actual shape, marking individual bad items unknown."""
    require(isinstance(record, dict), "expected a JSON object of read values")
    entries = [e for e in candidate["entries"] if e["kind"] != "computed"]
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
        values = value if many else [value]
        actual = "single"
        if many:
            actual = "per_picture" if len(values) == count and declared != "collection" else "collection"
        if actual != (declared if sequence else "single"):
            diagnostics.append(dict(kind="shape_mismatch", entry=name, declared=declared if sequence else "single", returned=actual))
        checked = []
        for i, item in enumerate(values):
            reason = None
            if item is None:
                reason = "reported_null"
            elif not valid_item(item, kind, entry):
                reason = "invalid_" + kind
            elif kind in ("position", "segment") and "frame" in candidate:
                frame = candidate["frame"]
                inclusive = frame["unit"] == "fraction" or entry.get("coordinates", frame.get("coordinates")) == "boundary"
                for point in item if kind == "segment" else [item]:
                    if any(v < 0 or (v > end if inclusive else v >= end) for v, end in zip(point, frame["extent"], strict=True)):
                        reason = "outside_extent"
                    elif frame["unit"] != "fraction" and any(v != int(v) for v in point):
                        reason = "non_integer_index"
                    if reason:
                        break
            if reason:
                try:
                    json.dumps(item, allow_nan=False)
                    evidence = item
                except ValueError:
                    evidence = repr(item)
                diagnostics.append(dict(kind="undetermined_value", entry=name, item=i, reason=reason, value=evidence))
            checked.append(None if reason else item)
        result[name] = checked if many else checked[0]
    return result


def compute(record, candidate, diagnostics):
    kinds = {e["name"]: e.get("item_kind", e["kind"]) for e in candidate["entries"]}
    for entry in candidate["entries"]:
        if entry["kind"] != "computed":
            continue
        inputs = {key: (kinds[key], record[key]) for key in entry["inputs"]}
        missing = [key for key, (_, value) in inputs.items() if value is None]
        if missing:
            value, reason = None, "undetermined input: " + ", ".join(missing)
        else:
            value, reason = reading.evaluate(entry["code"], inputs)
        if reason:
            diagnostics.append(dict(kind="undetermined_computation", entry=entry["name"], reason=reason))
        record[entry["name"]] = value


def render(record, candidate, stimulus):
    lines = [f"These entries describe one {stimulus}:"]
    for obj in candidate.get("objects", []):
        lines.append(f"{obj['name']}: {obj['recognition']}")
    if "frame" in candidate:
        lines.append("Coordinate frame: " + json.dumps(candidate["frame"], ensure_ascii=False))
    for e in candidate["entries"]:
        computed = e["kind"] == "computed"
        value = record[e["name"]]
        display = "undetermined" if value is None else json.dumps(value, ensure_ascii=False)
        source = f" [action of {e['actor']}]" if "actor" in e else ""
        if "coordinates" in e:
            source += f" [coordinates: {e['coordinates']}]"
        if computed:
            source = " [computed from the reading]"
        lines.append(f"{e['name']} = {display} ({e['definition']}){source}")
    return "\n".join(lines)


def reading_request(candidate, count):
    entries = [e for e in candidate["entries"] if e["kind"] != "computed"]
    description = {**candidate, "entries": entries}
    template = {}
    slots = 0
    for entry in entries:
        declared = entry["kind"]
        kind = entry["item_kind"] if declared in SEQUENCES else declared
        if kind == "enum":
            hint = "replace with one of " + json.dumps(entry["choices"])
        else:
            hint = {"number": 0, "boolean": False, "position": [0, 0], "segment": [[0, 0], [0, 0]]}[kind]
        size = count if declared == "per_picture" else 1
        template[entry["name"]] = [hint] * size if declared in SEQUENCES else hint
        slots += size
    prompt = (f"Read the supplied stimulus ({count} displayed picture(s)) into this description.\n"
              + json.dumps(description) + "\nReturn the template keys with observed values. "
              "Use one item per displayed picture for per_picture. For collection return the observed "
              "items in the defined order, or [] for an empty collection. Apply the declared frame and "
              "coordinate convention to positions and segment endpoints. Preserve observed cardinality. "
              "Use null for an undetermined observation. Return only the filled JSON object.\n" + json.dumps(template))
    return prompt, slots


def series(client, candidates, pictures, trials, prefix, questions, stimulus, k, thinking=False):
    def sample(job):
        index, seed = job
        candidate = candidates[index]
        _, images = pictures[index]
        prompt, slots = reading_request(candidate, len(images))
        diagnostics = []
        faults = []
        params = dict(max_tokens=max(MIN_READING_TOKENS, READING_BASE_TOKENS + slots * TOKENS_PER_SLOT) + (READING_THINKING_BUDGET if thinking else 0))
        if thinking:
            params.update(enable_thinking=True, thinking_budget=READING_THINKING_BUDGET)
        best = None
        selected_attempt = None
        for attempt in range(1, READING_ATTEMPTS + 1):
            notes = []
            try:
                record = validate(client.json(prompt, image=images, seed=seed, temperature=DEFAULT_TEMPERATURE if thinking else SAMPLING_TEMPERATURE,
                                              **params), candidate, len(images), notes)
                has_observation = any(map(observed, record.values()))
                if has_observation:
                    best, selected_attempt = record, attempt
                problems = [n for n in notes if n["kind"] == "extra_key" or
                            n["kind"] == "undetermined_value" and n["reason"] != "reported_null"]
                if not has_observation:
                    fault = "every read value is undetermined"
                elif problems:
                    fault = json.dumps(problems)
                else:
                    fault = None
            except ValueError as error:
                fault = str(error)
            diagnostics.extend(dict(n, attempt=attempt) for n in notes)
            if not fault:
                break
            faults.append(fault)
            prompt += "\nRevise the reading using the supplied stimulus and template. Return the complete JSON object. Fault: " + fault
        if best is None:
            return dict(seed=seed, faults=faults, record=None, diagnostics=diagnostics)
        record = best
        compute(record, candidate, diagnostics)
        text = render(record, candidate, stimulus)
        issues = []
        rating = forced_choice.rate(client, prefix, text, None, questions, issues)
        return dict(seed=seed, faults=faults, selected_attempt=selected_attempt, record=record, text=text, rating=rating, issues=issues, diagnostics=diagnostics)

    jobs = [(i, seed) for i, candidate in enumerate(candidates) if candidate for seed in range(k)]
    samples = dict(zip(jobs, ordered_map(client, sample, jobs), strict=True))
    rows, ratings, failures = [], [], []
    for i, trial in enumerate(trials):
        readings = [samples[i, seed] for seed in range(k)] if candidates[i] else []
        rows.append(dict(id=trial["id"], readings=readings))
        valid = [s["rating"] for s in readings if s["record"] is not None]
        issues = [issue for s in readings for issue in s.get("issues", [])]
        issues.extend(dict(kind="dropped_reading", seed=s["seed"], reason=s["faults"]) for s in readings if s["record"] is None)
        ratings.append({tag: mean(row[tag] for row in valid) for tag in valid[0]} if valid else
                       forced_choice.rate(client, prefix, None, None, questions, issues))
        failures.extend(dict(issue, trial=trial["id"]) for issue in issues)
    return rows, ratings, failures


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
    results = Counter()
    computation_faults = Counter()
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
                if note["kind"] == "undetermined_computation":
                    computation_faults[note["reason"]] += 1
            for entry in candidate["entries"]:
                if entry["kind"] == "computed":
                    value = record[entry["name"]]
                    label = {bool: "boolean", int: "number", float: "number", str: "string", list: "list",
                             type(None): "undetermined"}[type(value)]
                    results[label] += 1
    return dict(usable_schemas=sum(c is not None for c in candidates), unavailable=unavailable, removed=removed,
                ignored_fields=ignored_fields, undetermined_values=values, computed_results=results, computation_faults=computation_faults)
