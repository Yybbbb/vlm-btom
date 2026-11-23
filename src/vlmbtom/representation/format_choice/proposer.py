"""Design and validate a single trial-specific format per request."""
import ast
import json
import re

from ..quantity_code.execution import rejection_reason

ENTRY_LIMIT = 12
FULL_DESCRIPTION_ENTRY_LIMIT = 30
# The schema limit and its spelling in the model-facing English text.
COMPUTED_ENTRY_LIMIT, COMPUTED_LIMIT_WORD = 6, "six"
PROPOSAL_ATTEMPTS = 3
PROPOSAL_THINKING_BUDGET = 8000
PROPOSAL_OUTPUT_TOKENS = 12000
FORMS = ("positions", "grid", "scene_graph", "predicates")
CANDIDATES = (*FORMS, "everything")
SCALARS = ("number", "boolean", "enum", "position", "segment")
SEQUENCES = ("per_picture", "collection")
DESCRIPTIONS = {
    "positions": "Use continuous positions in a common frame with the surrounding layout.",
    "grid": "Describe the stimulus in a common grid.",
    "scene_graph": "Describe identified objects and the relations among them.",
    "predicates": "Express observations as testable statements.",
    "everything": "Cover visible objects, properties, relations and behavior regardless of relevance.",
}
INSTRUCTIONS = """
Design one {form} description. {description} Use up to {limit} entries.{relevance}
A reader with only the filled description should be able to reconstruct what each agent did,
the situation in which it acted and what else it could have done. Ground alternatives in the
display. Preserve order where the stimulus establishes it. Identify each agent's observed
action with a read entry whose "actor" is its exact object name.

Return a JSON object with "objects" and "entries". Each object has a unique "name" and
"recognition" giving its visible identifying features. Each entry has a unique "name" and
a one-sentence "definition". Describe only what can be seen or measured. This applies to
names, recognition cues, definitions and choices. Leave the question for the reader to
answer. Record what each agent's action physically changed in the scene, where this can be
seen or computed from read values. State what became possible or impossible, nearer or
farther, visible or hidden, or available or unavailable, and for which agent or object.
Compare with the situation before the action and, where the display determines it, with
what the other available actions would have changed. Read a directly visible change.
Use a computed entry when the change follows from other read values. Describe the physical
change only. Leave out reasons for acting, wants, intentions, beliefs, knowledge, and the
words of the answer options.
Avoid the scale vocabulary listed below throughout the description.

For one value use "kind" number, boolean, enum, position ([x,y]) or segment (two endpoint
positions). For one item per displayed picture use "kind":"per_picture". For a variable
number of items use "kind":"collection". Both require "item_kind" from the five single
types. Specify order if relevant. Give every enum a "choices" list of distinct strings.

A spatial description needs one shared "frame" with a "description", "unit" (fraction,
cell or pixel), "origin" (top_left, top_right, bottom_left or bottom_right), "x_axis"
(right or left), "y_axis" (down or up), and "extent":[width,height]. Both axes point
inward. Fractions span [0,1] in each dimension. Integer indices start at zero. In a cell
frame specify "coordinates":"cell" for indices below the extent, or "coordinates":"boundary"
for points up to and including the extent. A spatial entry may override this frame setting.
Describe the footprint of the frame. Pixel indices are below the extent.

Up to {computed_limit} entries within the limit may compute measurements from observations. Give each
"kind":"computed", "inputs" listing distinct read-entry names, and "code" defining a short
Python function compute(v). Its only input is a dictionary of those observations. Positions
and segments are tuples, and sequences and collections are lists. Use observed inputs
for stimulus-specific values. Return a finite number, Boolean, string, or a flat list of
those types. Return None when the inputs do not determine the measurement.

Example of the JSON structure for a printing demonstration:
{"objects":[{"name":"printer","recognition":"person wearing an apron beside the type case"},
{"name":"type","recognition":"raised metal letters in the composing stick"}],
"entries":[{"name":"letters_set","actor":"printer","kind":"collection","item_kind":"enum",
"choices":["A","B","C"],"definition":"Letters the printer sets in the stick, in printed order."},
{"name":"available_type","kind":"collection","item_kind":"enum","choices":["A","B","C"],
"definition":"Letters present in the type case."},
{"name":"length","kind":"computed","definition":"Number of letters set in the stick.",
"inputs":["letters_set"],"code":"def compute(v):\\n    return len(v['letters_set'])"}]}
Use the supplied stimulus for the design. Return the candidate object directly as JSON.
"""
CORRECTION = """Revise the candidate for the same stimulus and format. Preserve valid entries.
Return the complete candidate object. Resolve the following faults."""
FRAME_CORRECTION = """Place the coordinate frame in the top-level candidate object alongside objects
and entries. A frame written as an entry or inside its definition does not declare the frame.
For example, a normalized picture frame has this top-level field:
"frame":{"description":"The whole picture","unit":"fraction","origin":"top_left","x_axis":"right","y_axis":"down","extent":[1,1]}
Choose the unit, footprint and extent appropriate to your entries."""
FUNCTION_WORDS = set("""
a an the and or but nor for as at by from in into of on onto out over through to under with
about after before between inside outside within than up down off s t is am are was were be being
been have has had do does did doing can could may might must shall should will would it its
itself they their them themselves he him his she her hers herself we our you your i me my
this that these those there where when which who whom whose what whether why how each any all
both some no not neither either more most much less many very only already so then per
""".split())


def stem(word):
    # Recognize regular plural and verb inflections, including camel/snake case labels.
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("xes", "ches", "shes", "sses")):
        return word[:-2]
    for ending in ("ing", "ed", "s"):
        if word.endswith(ending) and len(word) > len(ending) + 2 and not word.endswith("ss"):
            root = word[:-len(ending)]
            return root[:-1] if len(root) > 2 and root[-1] == root[-2] and root[-1] not in "ls" else root
    return word


def words(text):
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return {stem(w) for w in re.findall(r"[a-z]+", spaced.lower())}


class NamedAlternatives(list):
    """Scene options shown in the prompt for a distribution question."""


def answer_words(questions):
    restricted = set()
    for _, labels in questions:
        if isinstance(labels, NamedAlternatives) or len(labels) < 2:
            continue
        low, high = words(labels[0]), words(labels[-1])
        restricted.update(low ^ high)
        for midpoint in labels[1:-1]:
            restricted.update(words(midpoint) - low - high)
    return restricted - words(" ".join(FUNCTION_WORDS))


def require(condition, fault):
    if not condition:
        raise ValueError(fault)


def check_frame(frame):
    require(isinstance(frame, dict) and isinstance(frame.get("description"), str) and frame["description"].strip(),
            "supply a frame with a description")
    origin = frame.get("origin")
    require(origin in ("top_left", "top_right", "bottom_left", "bottom_right"), "invalid frame origin")
    require(frame.get("x_axis") == ("right" if origin.endswith("left") else "left")
            and frame.get("y_axis") == ("down" if origin.startswith("top") else "up"), "axes must point inward")
    unit, extent = frame.get("unit"), frame.get("extent")
    require(unit in ("fraction", "pixel", "cell"), "unknown frame unit")
    require(isinstance(extent, list) and len(extent) == 2, "extent must be [width,height]")
    if unit == "fraction":
        require(all(type(n) in (int, float) and n == 1 for n in extent), "fraction extent must be [1,1]")
    else:
        require(all(type(n) is int and n > 0 for n in extent), "use positive integer dimensions")
    check_coordinates(frame, unit)


def check_coordinates(item, unit):
    if "coordinates" in item:
        require(unit == "cell" and item["coordinates"] in ("cell", "boundary"), "invalid cell coordinate convention")


def check_named(item, field, names, banned):
    require(isinstance(item, dict), "expected JSON object")
    for key in ("name", field):
        require(isinstance(item.get(key), str) and item[key].strip(), f"missing {key}")
    require(item["name"] not in names, f"duplicate name {item['name']}")
    fields = [item["name"], item[field]]
    if isinstance(item.get("choices"), list):
        fields.extend(c for c in item["choices"] if isinstance(c, str))
    matches = sorted(words(" ".join(fields)) & banned)
    require(not matches, "answer vocabulary: " + ", ".join(matches))


def check_computation(entry, read_names):
    inputs = entry.get("inputs")
    require(isinstance(inputs, list) and inputs and all(isinstance(i, str) and i in read_names for i in inputs)
            and len(set(inputs)) == len(inputs), "inputs must be distinct surviving read-entry names")
    code = entry.get("code")
    require(isinstance(code, str), "missing function code")
    reason = rejection_reason(code, "compute")
    require(reason is None, str(reason))
    function = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "compute")
    require(any(isinstance(n, ast.Return) and n.value is not None
                and not (isinstance(n.value, ast.Constant) and n.value.value is None)
                for n in ast.walk(function)), "function has no determinate return")


def entry_limit(form):
    return FULL_DESCRIPTION_ENTRY_LIMIT if form == "everything" else ENTRY_LIMIT


def clean_candidate(candidate, form, banned, removed):
    """Remove invalid members in dependency order. Keep the original declaration order."""
    require(isinstance(candidate, dict), "expected a candidate object")
    if set(candidate) == {form}:
        candidate = candidate[form]
        require(isinstance(candidate, dict), "wrapped candidate must be an object")
    for field in ("objects", "entries"):
        require(isinstance(candidate.get(field), list) and candidate[field],
                f"expected nonempty {field} list, received keys {list(candidate)}")
    frame = candidate.get("frame")
    frame_fault = None
    try:
        check_frame(frame)
    except ValueError as error:
        frame_fault = str(error)
        if form in ("positions", "grid"):
            raise
        if frame is not None:
            removed.append(dict(section="frame", item=frame, reason=frame_fault))
    object_names = (obj["name"] for obj in candidate["objects"]
                    if isinstance(obj, dict) and isinstance(obj.get("name"), str))
    banned = banned - words(" ".join(object_names))
    objects = {}
    for obj in candidate["objects"]:
        try:
            check_named(obj, "recognition", objects, banned)
            objects[obj["name"]] = obj
        except ValueError as error:
            removed.append(dict(section="objects", item=obj, reason=str(error)))
    entries = {}
    names = set()
    read_names = set()
    limit = entry_limit(form)
    def computed(item):
        return isinstance(item, dict) and item.get("kind") == "computed"

    # Reserve space for action entries first, then their possible read dependencies.
    order = sorted(enumerate(candidate["entries"]), key=lambda pair: (
        computed(pair[1]), not isinstance(pair[1], dict) or "actor" not in pair[1]))
    for index, entry in order:
        try:
            check_named(entry, "definition", names, banned)
            require(len(entries) < limit, f"at most {limit} entries")
            if computed(entry):
                require(len(entries) - len(read_names) < COMPUTED_ENTRY_LIMIT, f"at most {COMPUTED_LIMIT_WORD} computed entries")
                check_computation(entry, read_names)
            else:
                if "actor" in entry:
                    require(isinstance(entry["actor"], str) and entry["actor"] in objects, "actor must name a listed object")
                kind = entry.get("item_kind") if entry.get("kind") in SEQUENCES else entry.get("kind")
                require(kind in SCALARS, "invalid item type")
                if kind == "enum":
                    choices = entry.get("choices")
                    require(isinstance(choices, list) and choices and all(isinstance(c, str) and c.strip() for c in choices)
                            and len(set(choices)) == len(choices), "enum needs distinct nonempty choices")
                if kind in ("position", "segment"):
                    require(not frame_fault, frame_fault)
                    check_coordinates(entry, frame["unit"])
                read_names.add(entry["name"])
            entries[index] = entry
            names.add(entry["name"])
        except ValueError as error:
            removed.append(dict(section="entries", index=index, item=entry, reason=str(error)))
    require(any("actor" in e and not computed(e) for e in entries.values()),
            "no surviving read entry for an observed action")
    result = dict(objects=list(objects.values()), entries=[entries[i] for i in sorted(entries)])
    if frame is not None and not frame_fault:
        result["frame"] = frame
    return result


def question_labels(trial, queries, questions):
    displayed = trial.get("displayed_query")
    if displayed:
        return [(displayed["prompt"], displayed["labels"])]
    by_tag = {query["tag"]: query for query in queries}
    result = []
    for question, options, tags, scale in questions:
        if scale is None:
            result.append((question, NamedAlternatives(options)))
            continue
        query = by_tag[tags[0]]
        labels = [query[key] for key in ("low_label", "mid_label", "high_label") if key in query]
        result.append((question, labels))
    return result


def proposal_prompt(form, prefix, questions, banned):
    wording = INSTRUCTIONS.replace("{form}", form).replace("{description}", DESCRIPTIONS[form])
    wording = wording.replace("{computed_limit}", COMPUTED_LIMIT_WORD)
    wording = wording.replace("{limit}", str(entry_limit(form)))
    wording = wording.replace("{relevance}", "" if form == "everything" else " Select what matters for the question.")
    labels = "\n".join(
        q + ("\nAnswer options: " if isinstance(options, NamedAlternatives) else "\nScale labels: ")
        + json.dumps(options) for q, options in questions
    )
    return prefix + labels + "\n" + wording + "\nRestricted words (including inflections): " + ", ".join(sorted(banned))


def schema_fields(candidate):
    """Project onto the schema contract before a reader sees any proposer-supplied observations."""
    discarded = []
    conventions = []
    def keep(item, keys, section, name=None):
        for key in item:
            if key not in keys:
                discarded.append(dict(section=section, name=name, key=key, value=item[key],
                                      reason="undeclared schema field"))
        return {key: value for key, value in item.items() if key in keys}

    result = dict(objects=[keep(o, {"name", "recognition"}, "objects", o["name"]) for o in candidate["objects"]],
                  entries=[])
    frame_keys = {"description", "unit", "origin", "x_axis", "y_axis", "extent", "coordinates"}
    if "frame" in candidate:
        result["frame"] = keep(candidate["frame"], frame_keys, "frame")
    for entry in candidate["entries"]:
        keys = {"name", "kind", "definition"}
        if entry["kind"] == "computed":
            keys.update(("inputs", "code"))
        else:
            keys.add("actor")
            if entry["kind"] in SEQUENCES:
                keys.add("item_kind")
            kind = entry.get("item_kind", entry["kind"])
            if kind == "enum":
                keys.add("choices")
            if kind in ("position", "segment"):
                keys.add("coordinates")
        clean = keep(entry, keys, "entries", entry["name"])
        if "coordinates" in keys and "coordinates" not in clean and result["frame"]["unit"] == "cell":
            for key in ("frame", "frame_override"):
                nested = entry.get(key)
                if isinstance(nested, dict) and nested.get("coordinates") in ("cell", "boundary") and all(
                    nested.get(field, result["frame"][field]) == result["frame"][field]
                    for field in ("unit", "extent", "origin", "x_axis", "y_axis")
                ):
                    clean["coordinates"] = nested["coordinates"]
                    conventions.append(dict(entry=clean["name"], source=key, coordinates=clean["coordinates"]))
                    break
        result["entries"].append(clean)
    return result, discarded, conventions


def invalid_constant(token):
    raise ValueError(f"invalid JSON numeric literal: {token}")


def propose(client, form, prefix, questions, images, banned):
    prompt = proposal_prompt(form, prefix, questions, banned)
    attempts = []
    best = None
    requested_repairs = set()
    for attempt in range(PROPOSAL_ATTEMPTS):
        removed = []
        raw = None
        candidate = None
        try:
            raw = client.text(prompt, image=images, enable_thinking=True, thinking_budget=PROPOSAL_THINKING_BUDGET, max_tokens=PROPOSAL_OUTPUT_TOKENS)
            require(isinstance(raw, str) and raw.strip(), "empty proposal reply")
            data = raw.strip().removeprefix("```json\n").removesuffix("\n```")
            candidate = clean_candidate(json.loads(data, parse_constant=invalid_constant), form, banned, removed)
            reason = None
        except (ValueError, TimeoutError) as error:
            reason = str(error)
        attempts.append(dict(reason=reason, removed=removed))
        kinds = {"vocabulary" if r["reason"].startswith("answer vocabulary:") else "structure" for r in removed}
        if candidate is not None:
            if best is None or len(removed) <= len(attempts[best[0]]["removed"]):
                best = attempt, candidate
            if not (kinds - requested_repairs):
                break
        if "vocabulary" in kinds and "vocabulary" in requested_repairs:
            break
        requested_repairs.update(kinds)
        faults = []
        for loss in removed:
            item = loss["item"]
            label = item.get("name", loss["section"]) if isinstance(item, dict) else loss["section"]
            faults.append(f"{label}: {loss['reason']}")
        if reason:
            faults.append(reason)
        prompt = proposal_prompt(form, prefix, questions, banned) + "\n" + CORRECTION + "\n" + "\n".join(faults)
        if any("frame" in fault for fault in faults):
            prompt += "\n" + FRAME_CORRECTION
        if raw:
            prompt += "\nPrevious reply:\n" + raw
    selected = best[0] if best else None
    details = dict(attempts=attempts, selected_attempt=selected)
    if best is None:
        return None, details
    candidate, details["ignored_fields"], details["coordinate_overrides"] = schema_fields(best[1])
    return candidate, details
