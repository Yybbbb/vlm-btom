"""Score the ablations' rows together with the main model's and write their paired differences.

Every row is scored as the main model is (evaluation.scoring.score: r, MAE and R² = r², 95% intervals from 10,000
bootstrap draws over trials, seed 0). Each ablation also gets the paired difference of its two rows: the same draws
give both rows' r and MAE, and the interval is that of the difference. A difference is the VLM's side minus the other
side (the original papers' version, or code doing Bayes for component 7), so a negative r difference or a positive
MAE difference is what handing the component to the VLM costs.
"""
import json
from typing import NamedTuple

import numpy as np

from vlmbtom.evaluation.scoring import (CONSTANT_LABEL, headline_scopes, paired_statistics, participant_targets,
                                        score, scope_tags)
from vlmbtom.results import save, save_text

MAIN = "main_model"
# The folder of these ablations' results, per task (<task>/ablations_4_7/), and their overview (<model>/ablations_4_7.md).
OUTPUT = "ablations_4_7"
SUMMARY = "summary.json"


class Contrast(NamedTuple):
    """An ablation's comparison: the row whose component the VLM supplies minus the row with the other version."""

    ablation: str
    vlm_side: str
    other_side: str

    @property
    def name(self):
        return f"{self.vlm_side} minus {self.other_side}"


def strata(data):
    """Return the subsets scored apart within each scope: Wu's trials where red failed and where it succeeded."""
    if data["task"] not in ("wu1", "wu2"):
        return {}
    success = np.array([t["truth"]["frames"][-1]["red"] == t["truth"]["goal"] for t in data["trials"]])
    return {"fail r": ~success, "success r": success}


def write(out, main, rows, contrasts, failures):
    """Score rows (name -> one answer dict or None per trial, the main model's under MAIN) under out, with the paired
    differences of contrasts; write metrics.json, references.json, split_half.json (evaluation.scoring.score),
    summary.json and summary.md there, and return the summary records."""
    tags = main.tags
    aligned = {name: [row or dict.fromkeys(tags) for row in values] for name, values in rows.items()}
    scores = score(out, main.data, main.human, aligned, failures,
                   [(c.vlm_side, c.other_side) for c in contrasts])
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
            records["contrasts"].append(dict(scope=scope, ablation=contrast.ablation, vlm_side=contrast.vlm_side,
                                             other_side=contrast.other_side, r=difference["r"],
                                             mae=difference["mae"]))
    save(out / SUMMARY, records)
    save_text(out / "summary.md", summary_text(records, list(subsets)))
    return records


def _value(value):
    return "—" if value is None else f"{value:.4f}"


def _interval(values):
    point, low, high = values
    return f"{_value(point)} [{_value(low)}, {_value(high)}]"


def summary_text(records, subsets):
    """Return summary.md: every row's scores, then every ablation's paired differences."""
    rows = [["Scope", "Row", "n", "r [95%]", "MAE [95%]", "R² (= r²)", "Trials without prediction", *subsets]]
    for record in records["rows"]:
        label = CONSTANT_LABEL if record["row"] == "constant" else record["row"]
        rows.append([record["scope"], label, str(record["n"]), _interval(record["r"]), _interval(record["mae"]),
                     _value(record["r2"]), str(record["missing"]), *(_value(record[s]) for s in subsets)])
    differences = [["Scope", "Ablation", "Difference (VLM side minus other side)", "r [95%]", "MAE [95%]"]]
    for record in records["contrasts"]:
        differences.append([record["scope"], record["ablation"], f"{record['vlm_side']} minus {record['other_side']}",
                            _interval(record["r"]), _interval(record["mae"])])
    return (f"# {records['task']} ({records['setting']}): ablations of components 4-7\n\n"
            + _table(rows) + "\nPaired differences, over the same bootstrap draws:\n\n" + _table(differences))


def _table(rows):
    rows = [rows[0], ["---"] * len(rows[0]), *rows[1:]]
    return "".join("| " + " | ".join(row) + " |\n" for row in rows)


def write_overview(model_folder):
    """Write model_folder/ablations_4_7.md: every task's paired differences and the two rows' scores, from the
    tasks' ablations_4_7/summary.json; return its path, or None when no task has one."""
    found = sorted(model_folder.glob(f"*/{OUTPUT}/{SUMMARY}"))
    if not found:
        return None
    rows = [["Task", "Scope", "Ablation", "VLM side: r / MAE", "Other side: r / MAE", "Δr [95%]", "ΔMAE [95%]"]]
    for path in found:
        records = json.loads(path.read_text())
        scores = {(r["scope"], r["row"]): r for r in records["rows"]}
        for c in records["contrasts"]:
            left, right = scores[c["scope"], c["vlm_side"]], scores[c["scope"], c["other_side"]]
            rows.append([records["task"], c["scope"], f"{c['ablation']}: {c['vlm_side']} − {c['other_side']}",
                         f"{_value(left['r'][0])} / {_value(left['mae'][0])}",
                         f"{_value(right['r'][0])} / {_value(right['mae'][0])}",
                         _interval(c["r"]), _interval(c["mae"])])
    path = model_folder / f"{OUTPUT}.md"
    save_text(path, f"# {model_folder.name}: ablations of components 4-7\n\nA difference is the VLM's side minus the "
                    "other side; intervals are paired bootstrap intervals (10,000 draws over trials).\n\n"
                    + _table(rows))
    return path
