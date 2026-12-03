"""The whole-reading match as an ablation (the A/B check): does a reading's whole text match the trial's pictures?

One option question per reading, thinking off: the instruction text (pictures not shown), the pictures the reading
was read from, labelled and captioned as in the reading request, the whole reading as the rule check shows it, and
QUESTION with the options Yes and No in OPTION_ROTATIONS cyclic orders. It is read as the participant questions are
(forced_choice.rate): the letter probabilities normalized within each order and averaged over the orders. P(Yes) is
the reading's weight; a letter missing from the top log-probabilities leaves the reading without a result.
"""
from ..vlm.client import OPTION_ROTATIONS, TransportFailure, join, ordered_map

QUESTION = "Does the description match the pictures?"
OPTIONS = ("Yes", "No")
UNCOVERED = "option letters missing from the top log probabilities; answer missing"


def match_question(prefix, shown, text):
    """Return the question for one reading text: the instruction text prefix, the pictures of shown
    (inputs.Stimulus) with their caption, the reading and QUESTION (score_options adds the options)."""
    return join(prefix, shown.parts, shown.caption + "\n\n" + text + "\n\n" + QUESTION)


def yes_probability(client, question, position):
    """Ask question with the options Yes and No in OPTION_ROTATIONS cyclic orders at position (score_options adds
    option_order: 0 lists Yes first, 1 No first). Return (P(Yes), None), the letter probabilities normalized within
    each order and averaged, or (None, issue) after a transport failure or with a letter missing from the top
    log-probabilities in either order."""
    try:
        scores = client.score_options(question, list(OPTIONS), position=position, rotations=OPTION_ROTATIONS)
    except TransportFailure as error:
        return None, dict(reason=f"transport failure: {error}")
    if not scores.covered:
        return None, dict(reason=UNCOVERED, mass=scores.mass, missing_options=scores.missing_options)
    return scores.probs[OPTIONS.index("Yes")], None


def check_trials(client, ids, headers, stimuli, environments, readings, indices, failures, position):
    """Ask the whole-reading match of every reading of every trial with an environment, as the stage
    "whole_reading_match" at position (the task) with each trial and reading.

    headers hold the instruction text, stimuli the trial's pictures (inputs.Stimulus), environments the trial's
    environment (None without one: its readings are not asked about), readings the reading texts by format and
    indices each reading's index in run_task by format (its position's reading and its reading_index in failures).
    Return one record per trial: by format, each reading's P(Yes), or None with the reason. Readings without P(Yes) (a
    transport failure, or a letter missing from the top log-probabilities) are recorded in failures
    (invalid_whole_reading_match).
    """
    jobs = [(i, name, j) for i in range(len(ids)) if environments[i] is not None
            for name, texts in readings[i].items() for j in range(len(texts))]

    def ask(job):
        i, name, j = job
        return yes_probability(client, match_question(headers[i], stimuli[i], readings[i][name][j]),
                               dict(position, stage="whole_reading_match", trial=ids[i], format=name,
                                    reading=indices[i][name][j]))

    replies = dict(zip(jobs, ordered_map(client, ask, jobs), strict=True))
    results = []
    for i, t in enumerate(ids):
        checked = {}
        for name, texts in readings[i].items():
            checked[name] = []
            for j in range(len(texts)):
                if environments[i] is None:
                    checked[name].append(dict(p_yes=None, error="the trial has no environment"))
                    continue
                p_yes, issue = replies[i, name, j]
                if issue is not None:
                    failures.append(dict(kind="invalid_whole_reading_match", trial=t, candidate=name,
                                         reading_index=indices[i][name][j], **issue))
                checked[name].append(dict(p_yes=p_yes, error=None if issue is None else issue["reason"]))
        results.append(dict(id=t, readings=checked))
    return results
