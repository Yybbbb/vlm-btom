"""The rating-agreement format choice, an ablation of component 0's value score."""
from statistics import mean

# Entry cost of the rating-agreement rule, as first set; never tuned.
ENTRY_COST = 0.01


def rating_agreement_choice(ratings, costs, valid, questions):
    """Select one trial's format by agreement with the rating from its everything format, minus ENTRY_COST per entry.

    ratings maps each format to its forced-choice answers (mean over its rated readings), costs to its number
    of entries and valid to whether it has a valid reading. The reference is everything's answers, or, without a
    valid everything reading, the mean over the valid formats. Per question, closeness is 1 minus the mean
    absolute difference from the reference divided by the scale's span (1 for a distribution question);
    usefulness is its mean over the questions and value = usefulness - ENTRY_COST * entries. The highest value
    wins; ties go to fewer entries, then the name. Missing answers (None) are left out; a format with no question
    to compare has no value. Return chosen (None without a valued format), reference_source, reference and
    per format usefulness, cost and value.
    """
    available = [row for name, row in ratings.items() if valid[name]]
    source = "everything" if valid["everything"] else "mean" if available else None
    reference = ratings["everything"] if source == "everything" else {
        tag: mean(values) if (values := [row[tag] for row in available if row[tag] is not None]) else None
        for tag in (available[0] if available else ())
    }
    candidates = {}
    for name, row in ratings.items():
        usefulness = value = None
        if valid[name]:
            differences = []
            for _, _, tags, scale in questions:
                span = scale[1] - scale[0] if scale else 1
                pairs = [(row[tag], reference[tag]) for tag in tags if row[tag] is not None and reference[tag] is not None]
                if pairs:
                    differences.append(mean(abs(a - b) / span for a, b in pairs))
            if differences:
                usefulness = 1 - mean(differences)
                value = usefulness - ENTRY_COST * costs[name]
        candidates[name] = dict(usefulness=usefulness, cost=costs[name], value=value)
    eligible = [name for name in candidates if candidates[name]["value"] is not None]
    chosen = min(eligible, key=lambda n: (-candidates[n]["value"], costs[n], n), default=None)
    return dict(chosen=chosen, reference_source=source, reference=reference, candidates=candidates)
