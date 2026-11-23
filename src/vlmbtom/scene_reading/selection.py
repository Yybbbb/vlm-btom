"""Group identical scenes and rank them by picture error and reply support."""

from collections import Counter
import json


ALL_CANDIDATES_REJECTED = "all candidates rejected"


def groups(candidates):
    """Return lists of candidate indices with identical scenes, ordered by first appearance.

    Each entry in candidates must contain a JSON-serializable scene. Missing scenes
    raise KeyError and unsupported values raise TypeError.
    """
    grouped = {}
    for index, candidate in enumerate(candidates):
        key = json.dumps(candidate["scene"], sort_keys=True)
        grouped.setdefault(key, []).append(index)
    return list(grouped.values())


def merge(candidates, sources):
    """Return first representatives with source lists combined under the sources key.

    Each candidate has a scene and a list of source identifiers. Keep individual
    null scenes so each rejection retains its reason. Missing fields raise KeyError.
    """
    representatives = {}
    for group in groups(candidates):
        first = group[0]
        if candidates[first]["scene"] is None:
            for index in group:
                representatives[index] = candidates[index]
        else:
            identifiers = [source for index in group for source in candidates[index][sources]]
            representatives[first] = dict(candidates[first], **{sources: identifiers})
    return [representatives[index] for index in sorted(representatives)]


def score(candidates, error):
    """Apply error(scene) once per valid distinct scene in candidates and return None.

    Set each candidate's error to the result or None for candidates with reasons.
    Required keys are scene and reasons. KeyError and renderer errors propagate.
    """
    valid = [candidate for candidate in candidates if not candidate["reasons"]]
    for candidate in candidates:
        candidate["error"] = None
    for group in groups(valid):
        value = error(valid[group[0]]["scene"])
        for index in group:
            valid[index]["error"] = value


def select(candidates, support_field=None, consensus=None):
    """Return the winning index and an audit with minimum, tied and failure.

    With consensus=(decision key, assembly function, validation function), return
    the voted scene and vote audit. Candidates carry error and scene. For merged candidates support_field names
    the list of source replies. Missing fields raise KeyError. Fully rejected proposals return None.
    """
    valid = [i for i, c in enumerate(candidates) if c["error"] is not None]
    minimum = min((candidates[i]["error"] for i in valid), default=None)
    tied = [i for i in valid if candidates[i]["error"] == minimum]
    audit = dict(minimum=minimum, tied=[i + 1 for i in tied], failure=None)
    if not tied:
        audit["failure"] = ALL_CANDIDATES_REJECTED
    if consensus is not None:
        return voted_scene(candidates, tied, audit, *consensus)
    if not tied:
        return None, audit
    tied_candidates = [candidates[i] for i in tied]
    support = {}
    for group in groups(tied_candidates):
        first = tied[group[0]]
        support[first] = 0
        for index in group:
            candidate = tied_candidates[index]
            support[first] += len(candidate[support_field]) if support_field else 1
    return max(support, key=support.get), audit


def voted_scene(candidates, tied, audit, decision, assemble, validate):
    """Vote on labels and decision among tied indices in candidates using assemble and validate.

    Extend audit and return a scene and audit with minimum, tied, votes, unresolved and failure.
    Malformed candidate records raise KeyError or ValueError."""
    audit.update(votes={}, unresolved=[])
    if audit["failure"]:
        return None, audit
    replies = [json.loads(candidates[i]['raw']) for i in tied]
    keys = [str(i) for i in range(1, len(replies[0]['labels']) + 1)]
    winners = {}
    for key in [*keys, decision]:
        if key == decision:
            values = [r[key] for r in replies]
        else:
            values = [r['labels'][int(key)-1] for r in replies]
        counts = Counter(values)
        audit['votes'][key] = dict(counts)
        value, count = counts.most_common(1)[0]
        if count * 2 > len(tied):
            winners[key] = value
        else:
            audit['unresolved'].append(key)
    if audit['unresolved']:
        audit['failure'] = 'no majority for ' + ', '.join(audit['unresolved'])
        return None, audit
    choice = winners.pop(decision)
    voted = [winners[key] for key in keys]
    try:
        scene = assemble({'labels': voted, decision: choice})
        problem = validate(scene)
        if problem:
            raise ValueError(problem if isinstance(problem, str) else ', '.join(problem))
    except ValueError as exc:
        audit['failure'] = str(exc)
        return None, audit
    return scene, audit
