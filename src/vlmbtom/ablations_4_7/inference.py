"""Component 7's ablation: the VLM writes each reading's posterior directly, in place of component 6's likelihood and
code doing Bayes.

Everything else is the main model's: the same readings, the same states with the same priors (written into the
prompt), the equal-weight mixtures over a format's readings and over the formats, and component 8. One request per
reading, as the main model's component 6, so the two rows differ in what is asked and who combines the evidence, not
in how many requests are made. The prompt keeps component 6's first part word for word (the behaviour and its
alternatives, written first) and lists the states in the same order; only the question differs.

Reading j of a format in a trial is asked at the stage "vlm_posterior" with the task, trial, format, the reading's
index in run_task and the attempt. Each reading's record stores likelihood = posterior / prior, so that the main model's component 7 (prior x
likelihood, normalized) gives back the VLM's posterior exactly and the rest of the main model's code runs unchanged.
"""
import math

import numpy as np

from vlmbtom.readouts.likelihood import (JOINT, JOINT_ATTEMPTS, JOINT_CORRECTION, JOINT_OUTPUT_TOKENS, mixed,
                                         reading_record, state_order)
from vlmbtom.vlm.client import TransportFailure, join, ordered_map

from .saved import bayesian_rows, readings

ROW = "vlm_posterior"
# Component 6's instructions on the behaviour, kept word for word.
BEHAVIOUR = JOINT[JOINT.index("The description above"):JOINT.index("Then take each listed state")]
POSTERIOR = """

Mental states of {agent}, with the share of trials in which {agent} is in each state before any behaviour is seen:
{states}

""" + BEHAVIOUR + """Then, taking into account both the behaviour and how common each state is before any behaviour is seen, give the
probability, in percent, that {agent} is in each listed state. Write a whole number from 0 to 100 for every state;
the numbers must add up to 100.
Return JSON {{"shows_behaviour": true, "behaviour": "...", "alternatives": "...", "posterior": [{{"state": "S1",
"percent": 50}}]}} with one item per listed state."""
POSTERIOR_KEYS = {"shows_behaviour", "behaviour", "alternatives", "posterior"}
# A posterior's percents may add up to 100 within this much (rounding many whole numbers).
SUM_TOLERANCE = 1
# A reading is "certain" when exactly one state gets at least this many percent (as likelihood.joint_checks).
HIGH = 80


def check_posterior(reply, ids):
    """Return the fields of a posterior reply with each state's percent in the order of ids. Raise ValueError unless
    every listed state has exactly one percent from 0 to 100 and they add up to 100 (within SUM_TOLERANCE)."""
    if not isinstance(reply, dict) or reply.keys() != POSTERIOR_KEYS:
        raise ValueError("expected exactly shows_behaviour, behaviour, alternatives and posterior")
    if type(reply["shows_behaviour"]) is not bool:
        raise ValueError("shows_behaviour must be true or false")
    for key in ("behaviour", "alternatives"):
        if not isinstance(reply[key], str):
            raise ValueError(f"{key} must be text")
    rows = reply["posterior"]
    if not isinstance(rows, list):
        raise ValueError("posterior must be a list")
    found = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"state", "percent"}:
            raise ValueError("each posterior item needs exactly state and percent")
        state, value = row["state"], row["percent"]
        if state not in ids:
            raise ValueError(f"{state!r} is not a listed state")
        if state in found:
            raise ValueError(f"{state} is listed twice")
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"the percent of {state} must be a number from 0 to 100")
        found[state] = value
    missing = [state for state in ids if state not in found]
    if missing:
        raise ValueError(f"no percent for {missing}")
    total = sum(found.values())
    if abs(total - 100) > SUM_TOLERANCE:
        raise ValueError(f"the percents add up to {total:g}, not 100")
    return dict(shows_behaviour=reply["shows_behaviour"], behaviour=reply["behaviour"].strip(),
                alternatives=reply["alternatives"].strip(), percents=[found[state] for state in ids])


def prompt(header, text, states, agent):
    """Return the request for one reading and the order in which it lists the states (component 6's order)."""
    ids = [f"S{i}" for i in range(1, len(states) + 1)]
    order = state_order(text, len(states))
    listing = "\n".join(f"{ids[k]}: {states[k]['state']} (prior {100 * states[k]['prior']:.1f}%)" for k in order)
    return join(header, text + POSTERIOR.format(agent=agent, states=listing)), [ids[k] for k in order]


def posterior_reading(client, header, text, weight, states, agent, position):
    """Ask for one reading's posterior, attempt k at position with attempt k; return its record (likelihood =
    posterior / prior) and its issues."""
    ids = [f"S{i}" for i in range(1, len(states) + 1)]
    request, order = prompt(header, text, states, agent)
    first, faults, value, issues = request, [], None, []
    priors = np.array([state["prior"] for state in states])
    for attempt in range(1, JOINT_ATTEMPTS + 1):
        try:
            value = check_posterior(client.json(request, position=dict(position, attempt=attempt),
                                                max_tokens=JOINT_OUTPUT_TOKENS), ids)
            break
        except TransportFailure as error:
            issues.append(dict(kind="transport_failure", reason=str(error)))
            return reading_record(weight, None, priors.tolist(), error=f"transport failure: {error}", order=order,
                                  faults=faults), issues
        except (KeyError, TypeError, ValueError) as error:
            faults.append(str(error))
            request = join(first, JOINT_CORRECTION.format(attempt=attempt, error=error))
    details = dict(order=order, faults=faults)
    if value is None:
        issues.append(dict(kind="invalid_posterior", reason=faults[-1]))
        return reading_record(weight, None, priors.tolist(), error=faults[-1], **details), issues
    details.update(shows_behaviour=value["shows_behaviour"], behaviour=value["behaviour"],
                   alternatives=value["alternatives"], percents=value["percents"])
    if not value["shows_behaviour"]:
        issues.append(dict(kind="no_behaviour_in_reading", reason="the reading does not show what the agent did"))
        return reading_record(weight, None, priors.tolist(), error="the reading does not show the behaviour",
                              **details), issues
    written = np.asarray(value["percents"], float) / sum(value["percents"])
    return reading_record(weight, (written / priors).tolist(), priors.tolist(), error=None, **details), issues


def vlm_posterior(main, failures, client, indices=None):
    """Return the row with the VLM's written posteriors (one answer dict or None per trial) and its outputs (the
    reading records per format and trial, and checks). With indices, ask only those trials (a pilot): the row is then
    None."""
    inputs = readings(main)
    states = main.states
    chosen = range(len(main.ids)) if indices is None else indices
    jobs = [(name, i, j) for name, rows in inputs.texts.items() for i in chosen for j in range(len(rows[i]))]

    def ask(job):
        name, i, j = job
        weight = main.models[name][i][0]["readings"][j]["weight"]
        return posterior_reading(client, inputs.headers[i], inputs.texts[name][i][j], weight, states, inputs.agent,
                                 dict(stage=ROW, task=main.task, trial=main.ids[i], format=name,
                                      reading=inputs.indices[name][i][j]))

    records = {name: [[] for _ in main.ids] for name in inputs.texts}
    for (name, i, j), (record, issues) in zip(jobs, ordered_map(client, ask, jobs), strict=True):
        records[name][i].append(record)
        failures.extend(dict(issue, trial=main.ids[i], candidate=name, reading_index=j, method=ROW) for issue in issues)
    models = {name: [mixed(rows[i]) if rows[i] else None for i in range(len(main.ids))]
              for name, rows in records.items()}
    outputs = dict(records={name: [rows[i] for i in chosen] for name, rows in records.items()},
                   checks=checks(main, records, chosen))
    if indices is not None:
        return None, outputs
    return bayesian_rows(main, models, states, failures, ROW), outputs


def checks(main, records, indices):
    """Summarize the written posteriors: readings asked, judged, without the behaviour, without a valid reply; the
    share of readings with exactly one state at HIGH percent or more, beside the main model's own per-reading
    posterior (prior x component 6, normalized); and the Jensen-Shannon divergence (bits) and correlation between the
    two on the readings where both exist."""
    pairs, counts = [], dict(readings=0, judged=0, without_behaviour=0, invalid=0, corrected=0)
    certain = dict(vlm_posterior=0, main_model=0)
    for name, rows in records.items():
        for i in indices:
            for j, record in enumerate(rows[i]):
                counts["readings"] += 1
                counts["corrected"] += bool(record.get("faults"))
                if record.get("percents") is None:
                    counts["invalid"] += 1
                    continue
                counts["judged"] += 1
                if record.get("shows_behaviour") is False:
                    counts["without_behaviour"] += 1
                main_posterior = main.models[name][i][0]["readings"][j]["posterior"]
                if record["posterior"] is None or main_posterior is None:
                    continue
                written, computed = np.asarray(record["posterior"]), np.asarray(main_posterior)
                certain["vlm_posterior"] += int((written * 100 >= HIGH).sum() == 1)
                certain["main_model"] += int((computed * 100 >= HIGH).sum() == 1)
                pairs.append((js_divergence(written, computed), correlation(written, computed)))
    both = len(pairs)
    divergences = [d for d, _ in pairs]
    correlations = [c for _, c in pairs if c is not None]
    return dict(counts, compared=both,
                exactly_one_high={k: v / both if both else None for k, v in certain.items()}, high=HIGH,
                js_divergence_bits=dict(mean=float(np.mean(divergences)) if both else None,
                                        median=float(np.median(divergences)) if both else None),
                correlation=dict(mean=float(np.mean(correlations)) if correlations else None,
                                 median=float(np.median(correlations)) if correlations else None))


def js_divergence(p, q):
    """Return the Jensen-Shannon divergence of two distributions, in bits (0 to 1)."""
    m = (p + q) / 2

    def kl(a):
        keep = a > 0
        return float(np.sum(a[keep] * np.log2(a[keep] / m[keep])))

    return (kl(p) + kl(q)) / 2


def correlation(p, q):
    """Return the Pearson correlation of two distributions over the states, or None when either is constant."""
    if np.ptp(p) == 0 or np.ptp(q) == 0:
        return None
    return float(np.corrcoef(p, q)[0, 1])
