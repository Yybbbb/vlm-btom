"""Evaluate direct and Bayesian ratings against participant responses and task references."""

import numpy as np

from .metrics import participant_means
from .metrics import corrected_correlation
from .metrics import participant_halves
from ..results import save

BOOTSTRAP_DRAWS = 10_000
PARTICIPANT_SPLITS = 1_000
RESAMPLING_SEED = 0
INTERVAL_PERCENTILES = (2.5, 97.5)
NOTE = "Direct and Bayesian ratings."
# The constant row is the proposal's floor, its "Random" condition; summaries show it under this label.
CONSTANT_LABEL = "Random (constant)"


def paired_statistics(predicted, observed):
    """Return signed r and mean absolute error between predicted and observed along the last axis."""
    if not (np.isfinite(observed).all() and np.isfinite(predicted).all()):
        mask = ~np.isfinite(observed) | ~np.isfinite(predicted)
        predicted = np.ma.array(predicted, mask=mask)
        observed = np.ma.array(observed, mask=mask)
        left = predicted - predicted.mean(axis=-1, keepdims=True)
        right = observed - observed.mean(axis=-1, keepdims=True)
        denominator = np.sqrt((left * left).sum(axis=-1) * (right * right).sum(axis=-1))
        correlation = np.ma.divide((left * right).sum(axis=-1), denominator)
        error = abs(predicted - observed).mean(axis=-1)
        return np.ma.array([correlation, error]).filled(np.nan)
    residual = predicted - observed
    left = predicted - predicted.mean(axis=-1, keepdims=True)
    right = observed - observed.mean(axis=-1, keepdims=True)
    denominator = np.sqrt((left * left).sum(axis=-1) * (right * right).sum(axis=-1))
    valid = (np.ptp(predicted, axis=-1) > 0) & (np.ptp(observed, axis=-1) > 0)
    correlation = np.divide((left * right).sum(axis=-1), denominator,
                            out=np.full(denominator.shape, np.nan), where=valid)
    return np.asarray([correlation, abs(residual).mean(axis=-1)])


def interval(samples):
    """Return percentile endpoints for finite samples, or null endpoints when none exist."""
    finite = samples[np.isfinite(samples)]
    return np.percentile(finite, INTERVAL_PERCENTILES).tolist() if len(finite) else [None, None]


def estimates(points, samples, failures, name, with_r2=False):
    """Summarize points and samples for name, recording nonfinite draw counts in failures.

    with_r2 adds R² = r² (the plan's and CogGym's definition, not 1 - SSres/SStot), its interval from the squared
    bootstrap draws of r; it is left out for paired differences and the split-half samples.
    """
    result = {}
    for metric, point, draws in zip(("r", "mae"), points, samples, strict=True):
        skipped = int((~np.isfinite(draws)).sum())
        if skipped:
            failures.append(dict(kind="skipped_draws", predictor=name, metric=metric, count=skipped,
                                 reason="undefined statistic in resample"))
        result[metric] = [float(point) if np.isfinite(point) else None, *interval(draws)]
    if with_r2:
        r, draws = points[0], np.asarray(samples[0])
        result["r2"] = [float(r * r) if np.isfinite(r) else None, *interval(draws * draws)]
    return result


def normalize(means, queries, groups):
    """Return a copy of trial-by-query means with groups normalized using minima from queries."""
    result = means.copy()
    tags = [query["tag"] for query in queries]
    for group in groups:
        columns = [tags.index(tag) for tag in group["tags"]]
        shifted = means[:, columns] - [queries[index]["min"] for index in columns]
        total = shifted.sum(axis=1, keepdims=True)
        result[:, columns] = np.divide(shifted, total, out=np.full_like(shifted, np.nan), where=total > 0)
    return result


def summarize(observed, predictors, failures, scope, contrasts):
    """Score observed trials against predictors in scope, keeping query rows together and logging failures."""
    included = np.isfinite(observed).any(axis=1)
    if not included.any():
        failures.append(dict(kind="unscored_scope", scope=scope, reason="no finite human means"))
        return dict(metrics={}, paired={})
    observed = observed[included]
    count = len(observed)
    indices = np.random.default_rng(RESAMPLING_SEED).integers(count, size=(BOOTSTRAP_DRAWS, count))
    draws = {}
    points = {}
    for name, values in predictors.items():
        values = values[included]
        points[name] = paired_statistics(values.ravel(), observed.ravel())
        draws[name] = paired_statistics(values[indices].reshape(len(indices), -1), observed[indices].reshape(len(indices), -1))
    scores = {name: estimates(points[name], draws[name], failures, f"{scope}/{name}", with_r2=True) for name in points}
    paired = {}
    for left, right in contrasts:
        name = left + " minus " + right
        paired[name] = estimates(points[left] - points[right], draws[left] - draws[right], failures, f"{scope}/{name}")
    return dict(metrics=scores, paired=paired)


def split_half(matrix, queries, groups, failures):
    """Split participant matrix repeatedly, normalize groups and compare halves across queries, recording failures."""
    samples = []
    for left, right in participant_halves(matrix, PARTICIPANT_SPLITS, RESAMPLING_SEED):
        left = normalize(left, queries, groups)
        right = normalize(right, queries, groups)
        valid = np.isfinite(left) & np.isfinite(right)
        samples.append(paired_statistics(left[valid], right[valid]) if valid.any() else (np.nan, np.nan))
    correlations, errors = np.asarray(samples).T
    summary = estimates(np.zeros(2), (correlations, errors), failures, "split_half")
    mean = float(np.nanmean(correlations)) if np.isfinite(correlations).any() else None
    return dict(n=matrix.shape[1], workers=len(matrix), r=mean, interval=summary["r"][1:],
                mae=float(np.nanmean(errors)) if np.isfinite(errors).any() else None,
                corrected=corrected_correlation(mean) if mean is not None and mean != -1 else None)


def reference_rows(data, ids):
    """Return the constant row for ids, the proposal's floor: each question's scale midpoint, or 1/n in a group of
    n questions in data."""
    queries = data["queries"]
    tags = [query["tag"] for query in queries]
    midpoint = [(query["min"] + query["max"]) / 2 for query in queries]
    for group in data.get("groups", []):
        for tag in group["tags"]:
            midpoint[tags.index(tag)] = 1 / len(group["tags"])
    return {"constant": [midpoint] * len(ids)}


def participant_targets(data, human):
    """Align participant responses in human to trials and queries in data.

    Return participant matrix and normalized trial means. Invalid shapes raise ValueError.
    """
    queries = data["queries"]
    tags = [query["tag"] for query in queries]
    groups = data.get("groups", [])
    ids = [trial["id"] for trial in data["trials"]]
    missing = [None] * len(human["participants"])
    matrix = np.array([[human["ratings"].get(trial, {}).get(tag, missing) for tag in tags] for trial in ids],
                      dtype=float).transpose(2, 0, 1)
    distributions = [group for group in groups if group.get("kind", "distribution") == "distribution"]
    means = normalize(participant_means(matrix), queries, distributions)
    return matrix, means


def _scales(data):
    """Map each question tag to its scale: probability for a distribution question, else (min, max)."""
    distribution = {tag for group in data.get("groups", []) if group.get("kind", "distribution") == "distribution"
                    for tag in group["tags"]}
    return {q["tag"]: "probability" if q["tag"] in distribution else (q["min"], q["max"]) for q in data["queries"]}


def _scopes(data):
    """Return the question groups by name, plus "ungrouped" for questions in no group."""
    groups = data.get("groups", [])
    scopes = {group["name"]: group["tags"] for group in groups}
    ungrouped = [q["tag"] for q in data["queries"] if not any(q["tag"] in group["tags"] for group in groups)]
    if ungrouped:
        scopes["ungrouped"] = ungrouped
    return scopes


def headline_scopes(data):
    """Return the scopes that pool questions: "pooled" when every question shares one scale, else each
    group (and the ungrouped questions) whose questions share one scale. Different scales are never pooled.
    """
    scales = _scales(data)
    if len(set(scales.values())) == 1:
        return ["pooled"]
    return [name for name, tags in _scopes(data).items() if len({scales[tag] for tag in tags}) == 1]


def scope_tags(data, scope):
    """Return the question tags of a scope: pooled, a group name, ungrouped or one question tag."""
    if scope == "pooled":
        return [q["tag"] for q in data["queries"]]
    return _scopes(data).get(scope, [scope])


def score(out, data, human, ratings, failures, contrasts):
    """Save scores under out for data, human responses and ratings.

    Record omissions in failures and paired differences for contrasts. Return summaries for the
    headline scopes (pooled, or each group when the questions are on different scales), then for
    each question. Invalid shapes raise ValueError.
    """
    queries = data["queries"]
    tags = [q["tag"] for q in queries]
    groups = data.get("groups", [])
    distributions = [g for g in groups if g.get("kind", "distribution") == "distribution"]
    ids = [t["id"] for t in data["trials"]]
    matrix, means = participant_targets(data, human)
    finite = np.isfinite(means)
    usable = finite.any(axis=1)
    for index in np.flatnonzero(~finite.all(axis=1)):
        missing_tags = [tag for tag, valid in zip(tags, finite[index]) if not valid]
        failures.append(dict(kind="missing_human", trial=ids[index], tags=missing_tags,
                             reason="missing rating mean or undefined group normalization"))
    predictors = {name: np.array([[row[tag] for tag in tags] for row in rows], dtype=float)[usable] for name, rows in ratings.items()}
    selected_ids = [trial for trial, keep in zip(ids, usable) if keep]
    references = reference_rows(dict(data, groups=distributions), selected_ids)
    save(out / "references.json", dict(ids=selected_ids, tags=tags,
                                       human=np.where(finite[usable], means[usable], None).tolist(), references=references))
    predictors.update({name: np.asarray(rows).reshape(len(rows), len(tags)) for name, rows in references.items()})
    scopes = _scopes(data)
    metrics = {}
    halves = {}
    for name, selected in scopes.items():
        columns = [tags.index(tag) for tag in selected]
        observed = means[usable][:, columns]
        scoped = {key: rows[:, columns] for key, rows in predictors.items()}
        metrics[name] = summarize(observed, scoped, failures, name, contrasts)
        applicable = [group for group in distributions if group["name"] == name]
        included = np.isfinite(means[:, columns]).any(axis=1)
        halves[name] = split_half(matrix[:, included][:, :, columns], [queries[i] for i in columns], applicable, failures)
    result = dict(groups=metrics) if groups else metrics["ungrouped"]
    if groups and len(metrics) == 1:
        result.update(next(iter(metrics.values())))
    reliability = dict(groups=halves) if len(halves) > 1 else next(iter(halves.values()))
    headline = headline_scopes(data)
    if headline == ["pooled"]:
        result["pooled"] = summarize(means[usable], predictors, failures, "pooled", contrasts)
    result["questions"] = {tag: summarize(means[usable, i:i+1], {k: v[:, i:i+1] for k, v in predictors.items()},
                                          failures, tag, contrasts) for i, tag in enumerate(tags)}
    save(out / "metrics.json", dict(note=NOTE, **result))
    save(out / "split_half.json", dict(note=NOTE, **reliability))
    pooled = {scope: result["pooled"] if scope == "pooled" else metrics[scope] for scope in headline}
    return {**pooled, **result["questions"]}


def summary_table(scores, count, headline):
    """Format headline and question scores of the VLM-alone baseline and the constant row (labelled Random, the
    proposal's floor) over count trials.

    headline names the scopes that pool questions (pooled, or each group); intervals are shown for them.
    A missing series shows dashes.
    """
    first = scores[headline[0]] if headline else next(iter(scores.values()))
    labels = {"frames/forced_choice": "VLM alone (frames/forced_choice)", "constant": CONSTANT_LABEL}
    columns = ["Series"]
    columns.extend(f"{scope} {metric} [95%]" for scope in headline for metric in ("r", "MAE"))
    columns.extend(f"{tag} {metric}" for tag in scores if tag not in headline for metric in ("r", "MAE"))
    columns.append("Trials")
    rows = [columns, ["---"] * len(columns)]
    for name, label in labels.items():
        cells = [label]
        for scope, summary in scores.items():
            metrics = summary["metrics"].get(name, {})
            for metric in ("r", "mae"):
                values = ["—" if v is None else f"{v:.4f}" for v in metrics.get(metric, [None] * 3)]
                cells.append(f"{values[0]} [{values[1]}, {values[2]}]" if scope in headline else values[0])
        cells.append(str(count) if name in first["metrics"] else "—")
        rows.append(cells)
    return "".join("| " + " | ".join(row) + " |\n" for row in rows)
