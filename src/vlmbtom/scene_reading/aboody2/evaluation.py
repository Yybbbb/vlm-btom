"""Score selected pirate readings against independent picture measurements."""

from .scene import quantities


def compare(scene, reference):
    """Compare scene with reference. Return beach, ship, map, via_map, island, missing, extra, distance, whole and quantities. Missing fields raise KeyError."""
    actual = set(map(tuple, scene["island"]))
    expected = set(map(tuple, reference["island"]))
    missing = len(expected-actual)
    extra = len(actual-expected)
    matches = {k: scene[k] == reference[k] for k in ("beach", "ship", "map", "via_map")}
    distance = missing + extra + sum(not value for value in matches.values())
    return dict(**matches, island=actual == expected, missing=missing, extra=extra,
                distance=distance, whole=distance == 0, quantities=quantities(scene))
