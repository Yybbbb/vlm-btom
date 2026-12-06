"""Design and validate a single trial-specific format per request."""
import json
import re

from PIL import Image

from ...config import ROOT
from ...vlm.client import MAX_OUTPUT_TOKENS, TransportFailure, join

ENTRY_LIMIT = 12
FULL_DESCRIPTION_ENTRY_LIMIT = 30
PROPOSAL_ATTEMPTS = 3
PROPOSAL_OUTPUT_TOKENS = MAX_OUTPUT_TOKENS
FORMS = ("positions", "grid", "scene_graph", "predicates")
CANDIDATES = (*FORMS, "everything")
SCALARS = ("number", "boolean", "enum", "position", "segment", "relation")
# Only these formats may use relation items ([subject, relation, object]).
RELATION_FORMS = ("scene_graph", "predicates")
SEQUENCES = ("per_picture", "collection")
# Every field an entry may declare: the union of the per-kind key sets written out in schema_fields.
ENTRY_SCHEMA_FIELDS = ("name", "kind", "item_kind", "definition", "actor", "choices", "coordinates")
# Every field the frame may declare; schema_fields keeps these.
FRAME_SCHEMA_FIELDS = ("description", "unit", "origin", "x_axis", "y_axis", "extent", "coordinates")
# A coordinate pair such as (2,3) or [0.5, 1]; written into a definition, it is a value of the reading.
VALUE_PAIR = re.compile(r"[\(\[]\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*[\)\]]")
DESCRIPTIONS = {
    "positions": "Use continuous positions in a common frame with the surrounding layout.",
    "grid": "Describe the stimulus in a common grid.",
    "scene_graph": "Describe identified objects and the relations among them.",
    "predicates": "Express observations as testable statements.",
    "everything": "Cover visible objects, properties, relations and behavior regardless of relevance.",
}
RECONSTRUCTION = """A reader with only the filled description should be able to reconstruct what each agent did
and the situation in which it acted."""
SELECTION = """Record each agent's observed actions and what the questions depend on; leave out what does not
matter for them."""
ITEM_KINDS = """For one value use "kind" number, boolean, enum, position ([x,y]) or segment (two endpoint
positions). For one item per displayed picture use "kind":"per_picture". For a variable
number of items use "kind":"collection". Both require "item_kind" from the five single
types."""
RELATION_ITEM_KINDS = """For one value use "kind" number, boolean, enum, position ([x,y]), segment (two endpoint
positions) or relation ([subject, relation, object]: three nonempty strings, names of your
choice, for a relation that can be seen, e.g. ["cup","on","table"]). For one item per
displayed picture use "kind":"per_picture". For a variable number of items use
"kind":"collection". Both require "item_kind" from the six single
types."""
INSTRUCTIONS = """
Design one {form} description. {description} Use up to {limit} entries.
{coverage} Preserve order where the stimulus establishes it.
Identify each agent's observed action with a read entry whose "actor" is its exact object name.

Return a JSON object with "objects" and "entries". Each object has a unique "name" and
"recognition" giving its visible identifying features. Each entry has a unique "name" and
a one-sentence "definition". Describe only what can be seen or measured. This applies to
names, recognition cues, definitions and choices. Leave the question for the reader to
answer. Every entry is read from the stimulus; do not compute entries from other entries.
Leave out reasons for acting, wants, intentions, beliefs, knowledge, and the words of the
answer options.
Avoid the scale vocabulary listed below throughout the description.

{kinds} Specify order if relevant. Give every enum a "choices" list of distinct strings.

A spatial description needs one shared "frame" in the top-level object, beside "objects" and
"entries", with a "description", "unit" (fraction, cell or pixel), "origin" (top_left,
top_right, bottom_left or bottom_right), "x_axis" (right or left), "y_axis" (down or up), and
"extent":[width,height]. Both axes point inward. Fractions span [0,1] in each dimension.
Integer indices start at zero. In a cell frame specify "coordinates":"cell" for indices
below the extent, or "coordinates":"boundary" for points up to and including the extent.
A spatial entry may override this frame setting.
Describe the footprint of the frame. Pixel indices are below the extent.

Example of the JSON structure for a printing demonstration:
{"objects":[{"name":"printer","recognition":"person wearing an apron beside the type case"},
{"name":"type","recognition":"raised metal letters in the composing stick"}],
"entries":[{"name":"letters_set","actor":"printer","kind":"collection","item_kind":"enum",
"choices":["A","B","C"],"definition":"Letters the printer sets in the stick, in printed order."},
{"name":"available_type","kind":"collection","item_kind":"enum","choices":["A","B","C"],
"definition":"Letters present in the type case."}]}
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


def definition_fault(entry):
    """Return why entry has no definition sentence, saying where a value was written in its place: as the definition
    (a list, number or boolean), or, without a definition, in a field outside the entry's and the frame's fields
    holding one (a frame written as an entry gets the frame correction instead)."""
    fault = "definition must be a sentence of text"
    if "definition" in entry:
        value = isinstance(entry["definition"], (list, int, float))
        return fault + ("; values belong to the reading" if value else "")
    declared = ENTRY_SCHEMA_FIELDS + FRAME_SCHEMA_FIELDS
    placed = sorted(key for key, value in entry.items() if key not in declared and isinstance(value, (list, int, float)))
    return fault + ("; values belong to the reading, not in " + ", ".join(placed) if placed else "")


def check_named(item, field, names, banned):
    require(isinstance(item, dict), "expected JSON object")
    for key in ("name", field):
        if not (isinstance(item.get(key), str) and item[key].strip()):
            raise ValueError(definition_fault(item) if key == "definition" else f"missing {key}")
    require(item["name"] not in names, f"duplicate name {item['name']}")
    fields = [item["name"], item[field]]
    if isinstance(item.get("choices"), list):
        fields.extend(c for c in item["choices"] if isinstance(c, str))
    matches = sorted(words(" ".join(fields)) & banned)
    require(not matches, "answer vocabulary: " + ", ".join(matches))


def entry_limit(form):
    return FULL_DESCRIPTION_ENTRY_LIMIT if form == "everything" else ENTRY_LIMIT


def kind_fault(form):
    """Return the fault for an entry of format kind form without a valid item type, naming the valid kinds."""
    names = [kind for kind in SCALARS if kind != "relation" or form in RELATION_FORMS]
    singles = ", ".join(names[:-1]) + " or " + names[-1]
    return (f'invalid item type: "kind" must be {", ".join(names)}, per_picture or collection; per_picture and '
            f'collection need "item_kind" from {singles}')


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
    # positions and grid need the frame: its fault fails the reply, after every entry is checked.
    framed = form in ("positions", "grid")
    try:
        check_frame(frame)
    except ValueError as error:
        frame_fault = str(error)
        if frame is not None and not framed:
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
    limit = entry_limit(form)
    # Reserve space for action entries first.
    order = sorted(enumerate(candidate["entries"]), key=lambda pair: not isinstance(pair[1], dict) or "actor" not in pair[1])
    for index, entry in order:
        try:
            check_named(entry, "definition", names, banned)
            require(entry.get("kind") != "computed", "computed entries are not part of a format; read every entry from the stimulus")
            require(len(entries) < limit, f"at most {limit} entries")
            if "actor" in entry:
                require(isinstance(entry["actor"], str) and entry["actor"] in objects, "actor must name a listed object")
            kind = entry.get("item_kind") if entry.get("kind") in SEQUENCES else entry.get("kind")
            require(kind in SCALARS, kind_fault(form))
            require(kind != "relation" or form in RELATION_FORMS, "relation items are only for scene_graph and predicates")
            # A boolean may name the one cell it tests; any other pair in a definition is a value.
            pairs = len(VALUE_PAIR.findall(entry["definition"]))
            require(pairs == 0 or (kind == "boolean" and pairs == 1),
                    "definition lists values: say what the entry measures and leave its values to the reading")
            if kind == "enum":
                choices = entry.get("choices")
                require(isinstance(choices, list) and choices and all(isinstance(c, str) and c.strip() for c in choices)
                        and len(set(choices)) == len(choices), "enum needs distinct nonempty choices")
            if kind in ("position", "segment") and not (frame_fault and framed):
                require(not frame_fault, frame_fault)
                check_coordinates(entry, frame["unit"])
            entries[index] = entry
            names.add(entry["name"])
        except ValueError as error:
            removed.append(dict(section="entries", index=index, item=entry, reason=str(error)))
    whole = [frame_fault] if frame_fault and framed else []
    if not any("actor" in e for e in entries.values()):
        whole.append("no surviving read entry for an observed action")
    require(not whole, "; ".join(whole))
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


def picture_size(shown):
    """Return the sentence giving the pixel size of the pictures of shown (inputs.Stimulus), or "" without pictures.

    The question picture's size is given only when it differs from the frames' one size. A missing picture raises.
    """
    sizes = []
    for picture in shown.parts:
        with Image.open(ROOT / picture.path) as image:
            sizes.append((picture.label, image.size))
    frames, question = sizes[:shown.frame_count], sizes[shown.frame_count:]

    def pixels(size):
        return f"{size[0]} × {size[1]} pixels"

    clauses = []
    common = {size for _, size in frames}
    if len(common) == 1:
        clauses.append(("The frame is " if len(frames) == 1 else "The frames are ") + pixels(frames[0][1]))
    elif frames:
        clauses.append("The frames differ in size: " + ", ".join(f"{label} is {pixels(size)}" for label, size in frames))
    for _, size in question:
        if common != {size}:
            clauses.append(("the" if clauses else "The") + f" question picture is {pixels(size)}")
    # After a list of frame sizes, a semicolon keeps the question picture out of the list.
    return ("; " if len(common) > 1 else " and ").join(clauses) + "." if clauses else ""


def proposal_prompt(form, prefix, questions, banned, shown=None):
    """Build the proposal request: instructions prefix, the trial's labelled pictures, caption and pixel size (shown),
    then the task."""
    wording = INSTRUCTIONS.replace("{form}", form).replace("{description}", DESCRIPTIONS[form])
    wording = wording.replace("{limit}", str(entry_limit(form)))
    wording = wording.replace("{coverage}", RECONSTRUCTION if form == "everything" else SELECTION)
    wording = wording.replace("{kinds}", RELATION_ITEM_KINDS if form in RELATION_FORMS else ITEM_KINDS)
    labels = "\n".join(
        q + ("\nAnswer options: " if isinstance(options, NamedAlternatives) else "\nScale labels: ")
        + json.dumps(options) for q, options in questions
    )
    text = labels + "\n" + wording + "\nRestricted words (including inflections): " + ", ".join(sorted(banned))
    if shown is None:
        return join(prefix, text)
    opening = "\n".join(line for line in (shown.caption, picture_size(shown)) if line)
    return join(prefix, shown.parts, (opening + "\n\n" if opening else "") + text)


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
    if "frame" in candidate:
        result["frame"] = keep(candidate["frame"], set(FRAME_SCHEMA_FIELDS), "frame")
    for entry in candidate["entries"]:
        keys = {"name", "kind", "definition", "actor"}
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


def propose(client, form, prefix, questions, shown, banned, position):
    """Ask for one format in up to PROPOSAL_ATTEMPTS replies, sending every fault of a reply that is not the last back
    for correction. Return the candidate of the attempt with the most surviving action entries, then the most surviving
    entries (a later attempt wins a tie), or None when no attempt has one, and details.

    Attempt k is the stage "format_proposal" at position (task and trial) with format form and attempt k.
    """
    prompt = proposal_prompt(form, prefix, questions, banned, shown)
    attempts = []
    best = None
    for attempt in range(PROPOSAL_ATTEMPTS):
        removed = []
        raw = None
        candidate = None
        try:
            # Thinking follows the global switch VLM_THINKING; the budget applies only with thinking on.
            raw = client.text(prompt, position=dict(position, stage="format_proposal", format=form, attempt=attempt),
                              max_tokens=PROPOSAL_OUTPUT_TOKENS)
        except TransportFailure as error:
            # A transport failure is no fault of the reply, so no correction is requested.
            attempts.append(dict(reason=f"transport failure: {error}", removed=[]))
            break
        try:
            require(isinstance(raw, str) and raw.strip(), "empty proposal reply")
            data = raw.strip().removeprefix("```json\n").removesuffix("\n```")
            candidate = clean_candidate(json.loads(data, parse_constant=invalid_constant), form, banned, removed)
            reason = None
        except ValueError as error:
            reason = str(error)
        attempts.append(dict(reason=reason, removed=removed))
        if candidate is not None:
            # Rank by surviving action entries, then surviving entries; a later attempt wins a tie.
            rank = sum("actor" in e for e in candidate["entries"]), len(candidate["entries"])
            if best is None or rank >= best[2]:
                best = attempt, candidate, rank
        if (not removed and reason is None) or attempt == PROPOSAL_ATTEMPTS - 1:
            break
        faults = []
        for loss in removed:
            item = loss["item"]
            label = item.get("name", loss["section"]) if isinstance(item, dict) else loss["section"]
            faults.append(f"{label}: {loss['reason']}")
        if reason:
            faults.append(reason)
        correction = "\n" + CORRECTION + "\n" + "\n".join(faults)
        if any("frame" in fault for fault in faults):
            correction += "\n" + FRAME_CORRECTION
        if raw:
            correction += "\nPrevious reply:\n" + raw
        prompt = join(proposal_prompt(form, prefix, questions, banned, shown), correction)
    selected = best[0] if best else None
    details = dict(attempts=attempts, selected_attempt=selected)
    if best is None:
        return None, details
    candidate, details["ignored_fields"], details["coordinate_overrides"] = schema_fields(best[1])
    return candidate, details
