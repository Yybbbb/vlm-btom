"""Score participant questions from option probabilities."""


from ..vlm.client import ordered_map
from ..scene_reading.sampling import OPTION_ROTATIONS

# Shared participant-instructions prefix from the readout protocol.
DEFAULT_INTRO = "Participants in a psychology experiment read these instructions:"


def header(instructions, introduction=DEFAULT_INTRO):
    """Return introduction and quoted instructions as the shared prompt prefix."""
    return f'{introduction}\n\n"""\n{instructions}\n"""\n\n'


def choices(queries, groups):
    """Yield question text, options, tags and rating scale for ungrouped queries and rows or alternatives defined by groups."""
    grouped = {tag for group in groups for tag in group["tags"]}
    for query in queries:
        if query["tag"] not in grouped:
            options = query.get("options", [query["high_label"], query["low_label"]])
            yield query["prompt"], options, [query["tag"]], (query["min"], query["max"])
    for group in groups:
        tags = group["tags"]
        if group["kind"] == "ratings":
            by_tag = {q["tag"]: q for q in queries}
            for tag in tags:
                query = by_tag[tag]
                prompt = group["question"] + "\n" + group["options"][tag]
                yield prompt, [query["high_label"], query["low_label"]], [tag], (query["min"], query["max"])
            continue
        if group["kind"] != "distribution":
            raise ValueError(f"Unknown question group {group['kind']}")
        yield group["question"], [group["options"][tag] for tag in tags], tags, None


def rate(client, prefix, block, images, questions, failures):
    """Score questions using client, prefix, input block and images. Return tag scores and log failures."""
    def score(item):
        """Return tag scores and issues for one question item. Client errors propagate."""
        question, options, tags, scale = item
        issues = []
        result = {}
        if block is None:
            midpoint = sum(scale) / 2 if scale else 1 / len(tags)
            result.update(dict.fromkeys(tags, midpoint))
            issues.append(dict(kind="missing_input", tags=tags, reason="unavailable input", value=midpoint))
            return result, issues
        scores = client.score_options(prefix + block + "\n\n" + question, options, image=images, rotations=OPTION_ROTATIONS)
        if not scores.covered:
            issues.append(dict(kind="uncovered_options", tags=tags, mass=scores.mass,
                                 missing_options=scores.missing_options,
                                 reason="one or more option letters missing from top log probabilities"))
        if scale:
            minimum, maximum = scale
            result[tags[0]] = minimum + (maximum - minimum) * scores.probs[0]
        else:
            result.update(zip(tags, scores.probs, strict=True))
        return result, issues

    result = {}
    for values, issues in ordered_map(client, score, questions):
        result.update(values)
        failures.extend(issues)
    return result
