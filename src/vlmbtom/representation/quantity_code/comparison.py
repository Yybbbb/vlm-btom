"""Adapt the task-specific quantity programs to representation comparison."""
from importlib import import_module

from . import proposer
from .execution import execute
from ...readouts.inputs import quantity_block


PROPOSAL_SEEDS = range(5)


def scene_module(module):
    """Resolve the quantity interface corresponding to the shared scene adapter."""
    return import_module(f"{__package__}.scenes.{module.__name__.rsplit('.', 1)[-1]}")


def generate(client, data, module, scenes, prefix, failures):
    module = scene_module(module)
    candidates = {}
    for seed in PROPOSAL_SEEDS:
        issues = [] if scenes else [dict(kind="failed_proposal", reason="no usable development scenes")]
        items = proposer.generate(client, prefix, scenes, seed, data["queries"], module, issues,
                                  data.get("groups", [])) if scenes else []
        for item in items:
            item["values"], item["errors"] = execute(item["code"], item["name"], scenes,
                                                     module.__name__, independent=True)
        name = f"seed-{seed}"
        candidates[name] = items
        failures.extend(dict(issue, proposal=name) for issue in issues)
    return candidates


def render(candidate, scene, module, index, failures):
    module = scene_module(module)
    entries = {}
    for item in candidate:
        name = item["name"]
        if index is None:
            values, errors = execute(item["code"], name, [scene], module.__name__, independent=True)
            value, error = values[0], errors[0]
        else:
            value, error = item["values"][index], item["errors"][index]
            if isinstance(value, str):
                value = float(value)
        if error:
            failures.append(dict(kind="quantity_error", name=name, reason=error))
        else:
            entries[name] = value, item["meaning"]
    text = quantity_block(entries, module.WORDS["stimulus"]) if entries else None
    return dict(text=text, data=entries, entries={name: pair[0] for name, pair in entries.items()})
