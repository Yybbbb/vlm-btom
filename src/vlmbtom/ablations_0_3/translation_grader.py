"""The built-in grader of scene translation: what the translator wrote (scene_translation.written of a record's scene)
compared, leaf by leaf, with the same part of the trial's true scene (drawing.true_scene), for the hand-filled case
study and for choosing trials. The Wu fields code derives from the frames are not graded.

Before the comparison:
- aboody1 eggs are graded by position: each egg [node, x, y] becomes {"cell": [x, y], "node": node}, the cell one leaf
  with a Manhattan distance (tagged blank if x or y is, else filled_in if either is, else stated) and the node a label
  the reading cannot give; prize_node becomes the cell of the egg it names (null, so wrong unless blank, when it names
  no single egg);
- every unordered list of the layout (Layout.unordered: walls and each wall's two cells, the boxes and the held box of a
  picture in Wu; buildings, parking spots and trucks in baker1; eggs in aboody1; land in aboody2) is matched by a
  minimum-cost assignment between the true and the translated items: a pair costs the number of its graded leaves
  that are not correct, then its summed Manhattan distance (pairs matched inside as well), weighted so that the
  assignment with the fewest wrong leaves always wins and the distance only breaks ties; what is left of the longer
  list comes last (missing or extra).
Paths in the grade are those of the matched scenes.

The grader's form and comparison are public for render and compare (render_and_compare.py), which compares
translations with other reference scenes: graded_form puts a scene (with a record's tags, each leaf a Leaf) in the
grader's form, and compare matches a translation with any reference scene in that form and gives each leaf's outcome;
grade uses both.

Each graded leaf of the truth is correct, wrong or blank (the translation's leaf is tagged blank, or lies under a blank
list or object), with the Manhattan distance where both leaves are pairs (cells or points); a truth leaf the translation
lacks (a shorter list) is missing, and a translated leaf the truth lacks (a longer list) is extra. Leaves the request
gives away (GIVEN) are reported as given and not graded. The grade counts the outcomes in all, by the translation's
tag, by the parts of scene_translation.GROUPS, and over the agent path (AGENT_PATH).
"""
import copy
import json
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .drawing import true_scene
from .scene_translation import (GROUPS, INT, LAYOUTS, PAIR, _is_leaf, _join, group_of, leaves, listof, matches, obj,
                                written)

# The leaves of each task's layout that record what the agent did: the blue player's cell, the boxes and the box held
# in every picture (Wu: the blue player helps or hinders by moving boxes), the student's cell in every picture
# (baker1), the field chosen (aboody1; the layout has no route), and whether the route goes to the map (aboody2; the
# route's curve is not in the layout, and its stops, the ship, map and beach, are layout).
_WU_AGENT = ("frames/*/blue", "frames/*/boxes", "display/*/held")
AGENT_PATH = {"wu1": _WU_AGENT, "wu2": _WU_AGENT, "baker1": ("path",), "aboody1": ("choice",),
              "aboody2": ("fetched_map",)}
# Leaves the request gives away, not graded: the grid's size where the pictures' size in pixels (Wu, baker1) or the
# measured grid lines (aboody2) give it, aboody1's constant entrance, and aboody1's node labels.
GIVEN = {"wu1": ("grid",), "wu2": ("grid",), "baker1": ("size",),
         "aboody1": ("left/entrance", "right/entrance", "left/eggs/*/node", "right/eggs/*/node"),
         "aboody2": ("width", "height")}
OUTCOMES = ("correct", "wrong", "blank", "missing", "extra", "given")
# The outcomes a leaf of each tag can have: a stated or filled-in leaf is never blank, a blank one never correct or
# wrong, and a missing leaf has no tag.
TAG_OUTCOMES = {"stated": ("correct", "wrong", "extra"), "filled_in": ("correct", "wrong", "extra"),
                "blank": ("blank", "extra")}
_GRADED_EGGS = obj(entrance=listof(INT, length=3), eggs=listof(obj(cell=PAIR, node=INT), unordered=True),
                   prize_node=PAIR)
# The layout each task is graded in: the translator's, with aboody1's eggs by position.
GRADED_LAYOUTS = dict(LAYOUTS, aboody1=LAYOUTS["aboody1"]._replace(
    fields=tuple((name, _GRADED_EGGS if name in ("left", "right") else field)
                 for name, field in LAYOUTS["aboody1"].fields)))


@dataclass(frozen=True)
class Leaf:
    """A leaf of a translated scene in the grader's form (graded_form with tags): its value and its tag."""

    value: object
    tag: str


def _wrapped(value, tags, path=""):
    """Return a copy of the translated scene with every leaf a Leaf carrying its tag."""
    if _is_leaf(value):
        return Leaf(value, tags[path])
    if isinstance(value, dict):
        return {key: _wrapped(item, tags, _join(path, key)) for key, item in value.items()}
    return [_wrapped(item, tags, _join(path, str(index))) for index, item in enumerate(value)]


def plain(value):
    """Return a value of the grader's form with every Leaf replaced by its value."""
    if isinstance(value, Leaf):
        return value.value
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


def _same(a, b):
    """Return whether two plain values are the same JSON (True is not 1, 1 is not 1.0)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _joined_tag(*tags):
    return "blank" if "blank" in tags else "filled_in" if "filled_in" in tags else "stated"


def _egg_field(field):
    """Return an aboody1 field (plain, or wrapped) in the grader's form: each egg {"cell": [x, y], "node": node} and
    prize_node the cell of the egg it names."""
    if not isinstance(field, dict):
        return field
    eggs, formed = field["eggs"], field["eggs"]
    if isinstance(eggs, list):
        formed = []
        for egg in eggs:
            if not isinstance(egg, list):
                formed.append(egg)
            elif isinstance(egg[0], Leaf):
                node, x, y = egg
                cell = [x.value, y.value] if x.value is not None and y.value is not None else None
                formed.append(dict(cell=Leaf(cell, _joined_tag(x.tag, y.tag)), node=node))
            else:
                formed.append(dict(cell=egg[1:], node=egg[0]))
    prize = field["prize_node"]
    named = [cell for egg, cell in zip(eggs, formed) if isinstance(egg, list)
             and plain(egg[0]) is not None and plain(egg[0]) == plain(prize)] if isinstance(eggs, list) else []
    if not isinstance(prize, Leaf):
        prize = named[0]["cell"]
    elif prize.value is not None:
        cell = named[0]["cell"] if len(named) == 1 else Leaf(None, prize.tag)
        prize = Leaf(cell.value, _joined_tag(prize.tag, cell.tag))
    return dict(entrance=field["entrance"], eggs=formed, prize_node=prize)


def _key(layout, value):
    """Return the sort key of a plain value of layout: null first, an object by its values in the layout's order."""
    if value is None:
        return (0,)
    if layout.kind == "dict":
        return (1, tuple(_key(field, value.get(name)) for name, field in layout.fields))
    if layout.kind == "list":
        return (1, tuple(_key(layout.item, item) for item in value))
    if layout.kind == "pair":
        return (1, tuple(value))
    return (1, value)


def _sorted(layout, value):
    """Return value with every unordered list in it sorted."""
    if layout.kind == "dict" and isinstance(value, dict):
        return {name: _sorted(field, value[name]) for name, field in layout.fields}
    if layout.kind == "list" and isinstance(value, list):
        items = [_sorted(layout.item, item) for item in value]
        return sorted(items, key=lambda item: _key(layout.item, plain(item))) if layout.unordered else items
    return value


def assignment(cost):
    """Return, for each row of cost (rows <= columns), the column of a minimum-cost assignment of every row to its
    own column (the Hungarian method with potentials, O(rows^2 columns))."""
    rows, columns = cost.shape
    u, v = np.zeros(rows + 1), np.zeros(columns + 1)
    owner = np.zeros(columns + 1, dtype=int)   # owner[j]: the row (from 1) assigned to column j; column 0 is a start
    way = np.zeros(columns + 1, dtype=int)
    for row in range(1, rows + 1):
        owner[0], column = row, 0
        least = np.full(columns + 1, np.inf)
        used = np.zeros(columns + 1, dtype=bool)
        while True:
            used[column] = True
            current = owner[column]
            reduced = np.full(columns + 1, np.inf)
            reduced[1:] = cost[current - 1] - u[current] - v[1:]
            better = ~used & (reduced < least)
            least[better] = reduced[better]
            way[better] = column
            open_least = np.where(used, np.inf, least)
            nearest = int(np.argmin(open_least))
            delta = open_least[nearest]
            u[owner[used]] += delta
            v[used] -= delta
            least[~used] -= delta
            column = nearest
            if owner[column] == 0:
                break
        while column:
            previous = way[column]
            owner[column] = owner[previous]
            column = previous
    chosen = [0] * rows
    for column in range(1, columns + 1):
        if owner[column]:
            chosen[owner[column] - 1] = column - 1
    return chosen


def _graded_pair(item, truth, mine, path, given):
    """Return the matched pair of items and its cost (leaves not correct, summed distance), given leaves left out."""
    pair = _aligned(item, truth, mine, path, given)
    graded = []
    _compare(*pair, path, graded)
    graded = [entry for entry in graded if not any(matches(pattern, entry[0]) for pattern in given)]
    return pair, (sum(outcome != "correct" for _, outcome, _, _ in graded),
                  sum(distance for _, _, _, distance in graded if distance is not None))


def _matched(item, truth, mine, path, given):
    """Return the items of an unordered list of the truth and of the translation (items of layout item, at path) put
    opposite each other by a minimum-cost assignment; what is left of the longer list comes last."""
    whole = listof(item, unordered=True)
    truth, mine = _sorted(whole, truth), _sorted(whole, mine)
    if not truth or not mine:
        return truth, mine
    slot = _join(path, "0")
    pairs = [[_graded_pair(item, t, m, slot, given) for m in mine] for t in truth]
    # An assignment's summed distance is below scale, so over a whole assignment the wrong count always decides first.
    scale = 1 + min(len(truth), len(mine)) * max(cost[1] for row in pairs for _, cost in row)
    cost = np.array([[wrong * scale + distance for _, (wrong, distance) in row] for row in pairs], dtype=float)
    if len(truth) <= len(mine):
        chosen = list(enumerate(assignment(cost)))
    else:
        chosen = sorted((t, m) for m, t in enumerate(assignment(cost.T)))
    paired_truth, paired_mine = {t for t, _ in chosen}, {m for _, m in chosen}
    aligned = [pairs[t][m][0] for t, m in chosen]
    return ([t for t, _ in aligned] + [x for i, x in enumerate(truth) if i not in paired_truth],
            [m for _, m in aligned] + [x for j, x in enumerate(mine) if j not in paired_mine])


def _aligned(layout, truth, mine, path, given):
    """Return copies of truth and mine (the wrapped translation) with every unordered list of layout matched."""
    if layout.kind == "dict" and isinstance(truth, dict) and isinstance(mine, dict):
        pairs = {name: _aligned(field, truth[name], mine[name], _join(path, name), given)
                 for name, field in layout.fields}
        return {name: pair[0] for name, pair in pairs.items()}, {name: pair[1] for name, pair in pairs.items()}
    if layout.kind == "list" and isinstance(truth, list) and isinstance(mine, list):
        if layout.unordered:
            return _matched(layout.item, truth, mine, path, given)
        heads = [_aligned(layout.item, t, m, _join(path, str(i)), given) for i, (t, m) in enumerate(zip(truth, mine))]
        n = len(heads)
        return ([t for t, _ in heads] + [_sorted(layout.item, t) for t in truth[n:]],
                [m for _, m in heads] + [_sorted(layout.item, m) for m in mine[n:]])
    return _sorted(layout, truth), _sorted(layout, mine)


def _distance(a, b):
    pair = lambda v: isinstance(v, list) and len(v) == 2 and all(type(n) in (int, float) for n in v)
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) if pair(a) and pair(b) else None


def _wrapped_leaves(value, path):
    if isinstance(value, Leaf):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _wrapped_leaves(item, _join(path, key))
    else:
        for index, item in enumerate(value):
            yield from _wrapped_leaves(item, _join(path, str(index)))


def _compare(truth, mine, path, graded):
    """Add (path, outcome, tag, distance) to graded for every leaf of truth and every extra leaf of mine."""
    if _is_leaf(truth):
        if not isinstance(mine, Leaf):
            raise ValueError(f"the translated scene has a list or object at {path} where the true scene has a value")
        if mine.tag == "blank":
            graded.append((path, "blank", mine.tag, None))
        else:
            outcome = "correct" if _same(truth, mine.value) else "wrong"
            graded.append((path, outcome, mine.tag, _distance(truth, mine.value)))
    elif isinstance(mine, Leaf):
        if mine.value is not None:
            raise ValueError(f"the translated scene has a value at {path} where the true scene has a list or object")
        graded.extend((p, "blank", mine.tag, None) for p, _ in leaves(truth, path))
    elif isinstance(truth, dict):
        for key in truth:
            _compare(truth[key], mine[key], _join(path, key), graded)
    else:
        for index in range(max(len(truth), len(mine))):
            sub = _join(path, str(index))
            if index >= len(mine):
                graded.extend((p, "missing", None, None) for p, _ in leaves(truth[index], sub))
            elif index >= len(truth):
                graded.extend((p, "extra", leaf.tag, None) for p, leaf in _wrapped_leaves(mine[index], sub))
            else:
                _compare(truth[index], mine[index], sub, graded)


def _counts(outcomes, kinds=OUTCOMES):
    found = Counter(outcomes)
    return {outcome: found[outcome] for outcome in kinds}


def _share(numerator, denominator):
    return numerator / denominator if denominator else None


def agent_path(task, graded):
    """Return the agent path error of one graded translation: over the leaves of AGENT_PATH[task], the outcome counts,
    the number of the truth's leaves, the summed Manhattan distance of its pair leaves (None without any), and the
    error 1 - correct / (truth leaves + extra), the share of the agent path not read right."""
    chosen = [g for g in graded if any(matches(pattern, g[0]) for pattern in AGENT_PATH[task])]
    counts = _counts((outcome for _, outcome, _, _ in chosen), OUTCOMES[:-1])
    truth = sum(counts[outcome] for outcome in ("correct", "wrong", "blank", "missing"))
    distances = [d for _, _, _, d in chosen if d is not None]
    return dict(counts, leaves=truth, distance=sum(distances) if distances else None,
                error=_share(truth - counts["correct"] + counts["extra"], truth + counts["extra"]))


def graded_form(task, scene, tags=None):
    """Return the part of a scene of task that the translator writes (scene_translation.written) in the grader's form:
    with tags (a translation record's {leaf path: tag}) every leaf a Leaf carrying its tag, else plain values; aboody1
    eggs by position (_egg_field); every unordered list in the grader's sort order (_sorted)."""
    value = written(task, scene)
    if tags is not None:
        value = _wrapped(value, tags)
    if task == "aboody1":
        value = dict(value, **{side: _egg_field(value[side]) for side in ("left", "right")})
    return _sorted(GRADED_LAYOUTS[task], value)


def _blank_at(mine, path):
    """Make the list or object at path of mine (a graded translation) one blank leaf, in place; nothing when mine has
    a leaf on the way."""
    parent, key, current = None, None, mine
    for segment in path.split("/"):
        if isinstance(current, dict):
            parent, key, current = current, segment, current[segment]
        elif isinstance(current, list) and int(segment) < len(current):
            parent, key, current = current, int(segment), current[int(segment)]
        else:
            return
    if isinstance(current, (dict, list)):
        parent[key] = Leaf(None, "blank")


def compare(task, reference, mine, unknown=()):
    """Compare mine (the graded_form of a translation, with its tags) with reference (the graded_form of a scene)
    leaf by leaf: every unordered list matched by the minimum-cost assignment, then each leaf's outcome. Return
    (path, outcome, tag, distance) for every leaf of the reference and every extra leaf of mine, with the matched
    scenes' paths; a given leaf (GIVEN) has the outcome "given" and no distance. unknown holds paths at which the
    reference has no value (a leaf stands there): the leaves under them are left out, and a list or object of mine
    there counts as one leaf."""
    layout, given = GRADED_LAYOUTS[task], GIVEN[task]
    if unknown:
        mine = copy.deepcopy(mine)
        for path in unknown:
            _blank_at(mine, path)
    reference, mine = _aligned(layout, reference, mine, "", given)
    found = []
    _compare(reference, mine, "", found)
    graded = []
    for path, outcome, tag, distance in found:
        if any(path == other or path.startswith(other + "/") for other in unknown):
            continue
        if any(matches(pattern, path) for pattern in given):
            graded.append((path, "given", tag, None))
        else:
            graded.append((path, outcome, tag, distance))
    return graded


def grade(task, trial, record):
    """Grade what one scene_translation record of trial in task wrote against drawing.true_scene(task, trial).

    Return leaves ({path: outcome}, given leaves included), distances ({path: Manhattan distance} where both leaves
    are pairs), counts (per outcome, given included), by_tag (per tag, the counts of the outcomes it can have,
    TAG_OUTCOMES, and for stated and filled_in correct_share = correct / (correct + wrong + extra)), by_group (per part
    of GROUPS, the counts and correct_of_all = correct over all its graded leaves), agent_path (agent_path) and error
    None; given leaves are left out of by_tag, by_group and agent_path. A record without a scene (it failed the
    structure check, or in transport) is not graded: every result is None and error says so."""
    if record["scene"] is None:
        return dict(leaves=None, distances=None, counts=None, by_tag=None, by_group=None, agent_path=None,
                    error="no translated scene: " + "; ".join(record["faults"]))
    graded = compare(task, graded_form(task, true_scene(task, trial)),
                     graded_form(task, record["scene"], record["tags"]))
    kept = [entry for entry in graded if entry[1] != "given"]
    by_tag = {}
    for tag, kinds in TAG_OUTCOMES.items():
        counts = _counts((outcome for _, outcome, t, _ in kept if t == tag), kinds)
        if tag != "blank":
            counts["correct_share"] = _share(counts["correct"], counts["correct"] + counts["wrong"] + counts["extra"])
        by_tag[tag] = counts
    by_group = {}
    for group, _ in GROUPS[task]:
        counts = _counts((outcome for path, outcome, _, _ in kept if group_of(task, path) == group), OUTCOMES[:-1])
        by_group[group] = dict(counts, correct_of_all=_share(counts["correct"], sum(counts.values())))
    return dict(leaves={path: outcome for path, outcome, _, _ in graded},
                distances={path: d for path, _, _, d in graded if d is not None},
                counts=_counts(outcome for _, outcome, _, _ in graded), by_tag=by_tag, by_group=by_group,
                agent_path=agent_path(task, kept), error=None)
