"""Refine a numbered hall reading by minimizing its reconstruction error."""
from vlmbtom.tasks.baker import MIN_PATH_CELLS

from heapq import heappop, heappush

from ..rules import check_hall_scene

from .reader import reconstruction_error


MIN_EXCURSION_STEPS = 2
# Per-picture compute allowance, including expansions used to discover equivalent drawings.
EXPANSION_BUDGET = 16


def neighbors(scene):
    """Return adjacent cell IDs in ascending order for each cell in scene."""
    coords = scene["cell_coordinates"]
    return {int(i): sorted(int(j) for j, (u, v) in coords.items()
                           if abs(x-u) + abs(y-v) == 1)
            for i, (x, y) in coords.items()}


def edits(path, adjacent):
    """Yield (kind, new path) for valid single edits to path using adjacent cell lists."""
    for i, cell in enumerate(path):
        for j in range(i + MIN_EXCURSION_STEPS, len(path)):
            if cell == path[j] and len(path) - (j-i) >= MIN_PATH_CELLS:
                yield "remove_excursion", path[:i+1] + path[j+1:]
    for i, cell in enumerate(path):
        for neighbor in adjacent[cell]:
            yield "insert_excursion", path[:i+1] + [neighbor, cell] + path[i+1:]
    if len(path) > MIN_PATH_CELLS:
        yield "drop_last", path[:-1]
    for neighbor in adjacent[path[-1]]:
        yield "add_last", [*path, neighbor]


def refine(image, reading, budget=EXPANSION_BUDGET):
    """Search single edits against image, starting at the path in reading.

    budget limits expanded paths. Return scene, error, starting_path, starting_error,
    edits, expansions, expansion_budget, budget_exhausted, alternative_paths,
    reproduces_picture and failure. Failed readings have a null scene.
    Raise ValueError for a negative budget.
    """
    if budget < 0:
        raise ValueError("negative expansion budget")
    scene = reading["scene"]
    result = dict(scene=None, starting_path=None, starting_error=None, error=None,
                  edits=[], failure=reading["failure"], expansions=0, expansion_budget=budget,
                  budget_exhausted=False, alternative_paths=[], reproduces_picture=None)
    if scene is None:
        return result
    adjacent = neighbors(scene)
    start = scene["path"]
    queue = []
    parents = {}
    scores = {}

    def discover(path, parent, kind):
        """Score unseen path, recording parent and edit kind in the frontier. Return None."""
        key = tuple(path)
        if key not in scores:
            score = reconstruction_error(image, dict(scene, path=path, final_cell=path[-1]))
            scores[key] = score
            parents[key] = (parent, kind)
            heappush(queue, (score, len(path), key))

    discover(start, None, None)
    result.update(starting_path=start, starting_error=scores[tuple(start)])
    while queue and result["expansions"] < budget:
        _, _, current = heappop(queue)
        result["expansions"] += 1
        for kind, candidate in edits(list(current), adjacent):
            discover(candidate, current, kind)
    result["budget_exhausted"] = bool(queue)
    valid = sorted((scores[p], len(p), p) for p in scores if len(p) >= MIN_PATH_CELLS)
    if not valid:
        return dict(result, failure="no path of at least two cells within expansion budget")
    error, _, path = valid[0]
    kept = dict(scene, path=list(path), final_cell=path[-1])
    try:
        check_hall_scene(kept)
    except ValueError as exc:
        return dict(result, failure=str(exc))
    result.update(scene=kept, error=error, reproduces_picture=error == 0,
                  alternative_paths=[list(p) for e, _, p in valid[1:] if e == 0])
    while parents[path][0] is not None:
        parent, kind = parents[path]
        result["edits"].append(dict(kind=kind, path=list(path), before=scores[parent], after=scores[path]))
        path = parent
    result["edits"].reverse()
    return result
