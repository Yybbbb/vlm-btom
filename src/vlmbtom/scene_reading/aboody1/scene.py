"""Check scene proposals and score their spatial agreement with a reference."""

from vlmbtom.tasks.aboody import ENTRANCE

# Participant pictures show these two fields.
SIDES = ('left', 'right')


def _triple(value):
    """Return whether a value is a node identifier and two integer coordinates."""
    return isinstance(value, list) and len(value) == 3 and all(type(n) is int for n in value)


def invalid(scene, axes):
    """Check scene against measured axes and return a list of violations. Missing field axes raise KeyError."""
    if not isinstance(scene, dict) or set(scene) != {'choice', *SIDES}:
        return ['invalid scene schema']
    reasons = []
    if scene['choice'] not in SIDES:
        reasons.append('invalid choice')
    for side in SIDES:
        field = scene[side]
        if not isinstance(field, dict) or set(field) != {'eggs', 'prize_node', 'entrance'}:
            reasons.append(f'{side} field schema')
            continue
        if not _triple(field['entrance']) or tuple(field['entrance']) != ENTRANCE:
            reasons.append(f'{side} invalid entrance')
        eggs = field['eggs']
        if not isinstance(eggs, list) or not all(map(_triple, eggs)):
            reasons.append(f'{side} invalid egg list')
            continue
        if not eggs:
            reasons.append(f'{side} empty field')
        nodes = [egg[0] for egg in eggs]
        if len({(x, y) for _, x, y in eggs}) != len(eggs):
            reasons.append(f'{side} shared cell')
        xs, ys = axes[side]
        if any(not (0 <= x < len(xs) and 0 <= y < len(ys)) for _, x, y in eggs):
            reasons.append(f'{side} egg outside field')
        if type(field['prize_node']) is not int or nodes.count(field['prize_node']) != 1:
            reasons.append(f'{side} prize does not identify exactly one egg')
    return reasons


def compare(scene, truth):
    """Compare scene with truth. Return left, right, choice, distance and whole. Missing fields raise KeyError and missing prize eggs raise StopIteration."""
    result = dict(choice=scene['choice'] == truth['choice'])
    distance = int(not result['choice'])
    for side in SIDES:
        proposed, target = scene[side], truth[side]
        positions = [{(x, y) for _, x, y in f['eggs']} for f in (proposed, target)]
        missing = len(positions[1] - positions[0])
        extra = len(positions[0] - positions[1])
        prizes = [next(e[1:] for e in f['eggs'] if e[0] == f['prize_node'])
                  for f in (proposed, target)]
        right = prizes[0] == prizes[1]
        result[side] = dict(exact=missing == extra == 0, missing=missing, extra=extra, prize=right)
        distance += missing + extra + int(not right)
    return dict(**result, distance=distance, whole=distance == 0)
