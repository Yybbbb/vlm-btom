"""Select nonempty candidates by mean development fit."""
from math import isfinite
from statistics import mean

ENTRY_COST = 0.01


def development_fit(row, observed, questions):
    scores = []
    for _, _, tags, scale in questions:
        span = scale[1] - scale[0] if scale else 1
        errors = [abs(row[tag] - observed[tag]) / span for tag in tags if isfinite(observed[tag])]
        if errors:
            scores.append(1 - mean(errors))
    return scores


def subset_fit_omission(trial_ids):
    """Explain why a named development subset cannot support leave-one-out fitting."""
    if trial_ids is not None and len(set(trial_ids)) == 1:
        return "Fit requires at least two development trials."
    return None


def selections(ratings, sizes, observed, questions):
    samples = {name: [development_fit(row, truth, questions) for row, truth in zip(rows, observed, strict=True)]
               for name, rows in ratings.items()}

    def rank(excluded=None):
        candidates = {name: dict(fit=mean(score for i, row in enumerate(rows) if i != excluded for score in row),
                                 size=sizes[name]) for name, rows in samples.items()}
        eligible = [name for name in candidates if sizes[name] > 0]
        if not eligible:
            raise ValueError("No rated candidate has any entries")
        winner = min(eligible, key=lambda name: (-candidates[name]["fit"], sizes[name], name))
        return dict(chosen=winner, candidates=candidates)

    return dict(**rank(), left_out=[rank(i)["chosen"] for i in range(len(observed))])


def choice_by_value(ratings, costs, valid, questions):
    """Select one trial's description by agreement with its full-description rating."""
    available = [row for name, row in ratings.items() if valid[name]]
    source = "everything" if valid["everything"] else "mean" if available else None
    reference = ratings["everything"] if source == "everything" else {
        tag: mean(row[tag] for row in available) for tag in (available[0] if available else ())
    }
    candidates = {}
    for name, row in ratings.items():
        usefulness = value = None
        if valid[name]:
            differences = []
            for _, _, tags, scale in questions:
                span = scale[1] - scale[0] if scale else 1
                differences.append(mean(abs(row[tag] - reference[tag]) / span for tag in tags))
            usefulness = 1 - mean(differences)
            value = usefulness - ENTRY_COST * costs[name]
        candidates[name] = dict(usefulness=usefulness, cost=costs[name], value=value)
    eligible = [name for name in candidates if candidates[name]["value"] is not None]
    chosen = min(eligible, key=lambda n: (-candidates[n]["value"], costs[n], n), default=None)
    return dict(chosen=chosen, reference_source=source, reference=reference, candidates=candidates)
