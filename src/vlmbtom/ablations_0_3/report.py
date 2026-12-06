"""Score the ablations' rows together with the main model's and write each row's paired difference from it.

Every row is scored as the main model is (evaluation.scoring.score: r, MAE and R² = r², 95% intervals from 10,000
bootstrap draws over trials, seed 0), as ablations_4_7.report scores its rows. Each row also gets its paired difference
from the main model: the same draws give both rows' r and MAE, and the interval is that of the difference. A difference
is the ablation's row minus the main model, so a positive r difference or a negative MAE difference is what the
ablation gains.
"""
import json
from typing import NamedTuple

import numpy as np

from vlmbtom.ablations_4_7.report import MAIN, SUMMARY, _interval, _table, _value, strata
from vlmbtom.evaluation.scoring import (CONSTANT_LABEL, headline_scopes, paired_statistics, participant_targets,
                                        score, scope_tags)
from vlmbtom.results import save, save_text

# The folder of these ablations' results, per task (<task>/ablations_0_3/), and their overview (<model>/ablations_0_3.md).
OUTPUT = "ablations_0_3"


class Contrast(NamedTuple):
    """An ablation's row minus the main model's."""

    ablation: str
    row: str

    @property
    def name(self):
        return f"{self.row} minus {MAIN}"


def write(out, main, rows, contrasts, failures):
    """Score rows (name -> one answer dict or None per trial, the main model's under MAIN) under out, with the paired
    differences of contrasts; write metrics.json, references.json, split_half.json (evaluation.scoring.score),
    summary.json and summary.md there, and return the summary records."""
    tags = main.tags
    aligned = {name: [row or dict.fromkeys(tags) for row in values] for name, values in rows.items()}
    scores = score(out, main.data, main.human, aligned, failures, [(c.row, MAIN) for c in contrasts])
    _, means = participant_targets(main.data, main.human)
    subsets = strata(main.data)
    records = dict(task=main.task, setting=main.folder.parent.name, rows=[], contrasts=[])
    for scope in headline_scopes(main.data):
        columns = [tags.index(tag) for tag in scope_tags(main.data, scope)]
        target = means[:, columns]
        metrics, paired = scores[scope]["metrics"], scores[scope]["paired"]
        for name, values in aligned.items():
            values = np.array([[row[tags[j]] for j in columns] for row in values], dtype=float)
            valid = np.isfinite(values) & np.isfinite(target)
            record = dict(scope=scope, row=name, n=int(valid.sum()), r=metrics[name]["r"], mae=metrics[name]["mae"],
                          r2=metrics[name]["r2"][0], missing=int((~np.isfinite(values).any(axis=1)).sum()))
            for label, mask in subsets.items():
                keep = valid & mask[:, None]
                r = paired_statistics(values[keep], target[keep])[0] if keep.sum() >= 2 else np.nan
                record[label] = float(r) if np.isfinite(r) else None
            records["rows"].append(record)
        for contrast in contrasts:
            difference = paired[contrast.name]
            records["contrasts"].append(dict(scope=scope, ablation=contrast.ablation, row=contrast.row,
                                             r=difference["r"], mae=difference["mae"]))
    save(out / SUMMARY, records)
    save_text(out / "summary.md", summary_text(records, list(subsets)))
    return records


def summary_text(records, subsets):
    """Return summary.md: every row's scores, then every row's paired difference from the main model."""
    rows = [["Scope", "Row", "n", "r [95%]", "MAE [95%]", "R² (= r²)", "Trials without prediction", *subsets]]
    for record in records["rows"]:
        label = CONSTANT_LABEL if record["row"] == "constant" else record["row"]
        rows.append([record["scope"], label, str(record["n"]), _interval(record["r"]), _interval(record["mae"]),
                     _value(record["r2"]), str(record["missing"]), *(_value(record[s]) for s in subsets)])
    differences = [["Scope", "Ablation", "Row minus main model", "Δr [95%]", "ΔMAE [95%]"]]
    for record in records["contrasts"]:
        differences.append([record["scope"], record["ablation"], record["row"], _interval(record["r"]),
                            _interval(record["mae"])])
    return (f"# {records['task']} ({records['setting']}): ablations of components 0-3\n\n"
            + _table(rows) + "\nPaired differences from the main model, over the same bootstrap draws:\n\n"
            + _table(differences))


def write_overview(model_folder):
    """Write model_folder/ablations_0_3.md: every task's paired differences and the two rows' scores, from the
    tasks' ablations_0_3/summary.json; return its path, or None when no task has one."""
    found = sorted(model_folder.glob(f"*/{OUTPUT}/{SUMMARY}"))
    if not found:
        return None
    rows = [["Task", "Scope", "Ablation", "Row: r / MAE", "Main model: r / MAE", "Δr [95%]", "ΔMAE [95%]"]]
    for path in found:
        records = json.loads(path.read_text())
        scores = {(r["scope"], r["row"]): r for r in records["rows"]}
        for c in records["contrasts"]:
            left, right = scores[c["scope"], c["row"]], scores[c["scope"], MAIN]
            rows.append([records["task"], c["scope"], f"{c['ablation']}: {c['row']}",
                         f"{_value(left['r'][0])} / {_value(left['mae'][0])}",
                         f"{_value(right['r'][0])} / {_value(right['mae'][0])}",
                         _interval(c["r"]), _interval(c["mae"])])
    path = model_folder / f"{OUTPUT}.md"
    save_text(path, f"# {model_folder.name}: ablations of components 0-3\n\nA difference is the ablation's row minus "
                    "the main model; intervals are paired bootstrap intervals (10,000 draws over trials).\n\n"
                    + _table(rows))
    return path
