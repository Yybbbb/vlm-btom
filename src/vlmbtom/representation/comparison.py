"""Prepare trial-aligned representations for readouts and later inference."""
import json

from ..results import save


def prepare(client, data, module, prefix, scenes, worlds, designs, rep, source_folder, failures):
    """Generate or reuse candidates and fill every trial.

    Client, task data, module and prefix supply generation context. Scenes and
    worlds align to trials. Designs maps names to generation,
    rendering and size functions. Save each design under rep. A source_folder
    supplies previously generated designs for transfer. Append issues to failures.
    Return trial texts and per-design sizes. Missing source files,
    alignment errors and service errors propagate.
    """
    trials = data["trials"]
    training = [scene for scene in scenes if scene is not None]
    texts = [{} for _ in trials]
    sizes = {}
    for design, (generate, render, size) in designs.items():
        if source_folder is not None:
            bank = json.loads((source_folder / f"{design}.json").read_text())["candidates"]
        else:
            bank = generate(client, data, module, training, prefix, failures)
        sizes[design] = {name: size(candidate) for name, candidate in bank.items()}
        records = []
        index = 0
        for i, (trial, scene, world) in enumerate(zip(trials, scenes, worlds, strict=True)):
            rendered = {}
            for name, candidate in bank.items():
                issues = []
                rendered[name] = (render(candidate, scene, module, None if source_folder is not None else index, issues)
                                  if world is not None else dict(text=None, data=None, entries={}))
                texts[i][f"{design}/{name}"] = rendered[name]["text"]
                failures.extend(dict(issue, trial=trial["id"], candidate=name, design=design) for issue in issues)
            records.append(dict(id=trial["id"], scene=scene, candidates=rendered))
            index += int(scene is not None)
        save(rep / f"{design}.json", dict(candidates=bank, trials=records))
    return texts, sizes
