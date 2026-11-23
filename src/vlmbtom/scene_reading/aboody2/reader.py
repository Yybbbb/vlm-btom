"""Rank numbered-region replies and assemble their minimum-error consensus."""

from ..selection import score, select as select_reading
from . import numbered
from .scene import invalid


def select(replies, reconstruction, regions):
    """Score the assembled replies and return candidate records and the consensus scene and audit."""
    candidates = []
    for reply in replies:
        scene = reply["scene"]
        reason = reply["reason"]
        if reason is None:
            try:
                scene = numbered.assemble(scene, regions)
                reason = invalid(scene, reconstruction.axes)
            except ValueError as exc:
                scene = None
                reason = str(exc)
        candidate = dict(reply, scene=scene, reasons=[reason] if reason else [])
        del candidate["reason"]
        candidates.append(candidate)
    score(candidates, reconstruction.error)
    policy = ("via_map", lambda r: numbered.assemble(r, regions), lambda s: invalid(s, reconstruction.axes))
    return candidates, select_reading(candidates, consensus=policy)
