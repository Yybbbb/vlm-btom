"""Component 2 as an ablation, the rule check: the VLM writes a trial's rules, then answers them for each reading.

Rules: one thinking request per trial, from the instruction text (pictures not shown) and the trial's environment.
Check: one thinking request per reading, text only: the rules and the whole reading. With several pictures every
rule is answered for every step from picture t to picture t + 1; with one picture, for that picture. Each answer is
a stated "yes" (the rule is followed) or "no" (broken). A reading that breaks rules is only down-weighted
(reweighting), never read again.
"""
from vlmbtom.readouts.bayesian import thinking_json
from vlmbtom.vlm.client import MAX_OUTPUT_TOKENS, MAX_THINKING_BUDGET, join, ordered_map

# Thinking tokens for the rules reply and for each reading's check reply: the service's maximum (the reply room after
# thinking is too, MAX_OUTPUT_TOKENS).
RULE_CHECK_THINKING_BUDGET = MAX_THINKING_BUDGET
MIN_RULES = 1
MAX_RULES = 10
ANSWERS = ("yes", "no")
# Rules request, after the instruction text and the trial's environment, for a trial of several pictures or one.
SEVERAL_RULES = """

Write the physical rules of this task that every step from one picture to the next must obey, as the instructions
and the situation above give them, for example how far something can move in one step or what nothing can pass
through. Write each rule as a question about one step, answered "yes" when the step follows the rule and "no" when
it breaks it, that a written description of the two pictures can answer. Write {low} to {high} rules.
Return JSON {{"rules":["..."]}}."""
SINGLE_RULES = """

Write the physical rules of this task that its one picture must obey, as the instructions and the situation above
give them, for example where something can be or what cannot overlap. Write each rule as a question about the
picture, answered "yes" when the picture follows the rule and "no" when it breaks it, that a written description of
the picture can answer. Write {low} to {high} rules.
Return JSON {{"rules":["..."]}}."""
# Check request, after one reading's text.
SEVERAL_CHECK = """

Rules of this trial, each a question about one step from a picture to the next:
{rules}

Judge from the description above alone; a value given as undetermined breaks no rule. Entries recorded per picture
list pictures 0 to {last} in order. For every step from picture t to picture t + 1, for t from 0 to {before}, answer
every rule "yes" if the step follows it or "no" if it breaks it.
Return JSON {{"steps":[{{"from":0,"to":1,"answers":["..."]}}]}} with one item per step in order, each with one
answer per rule in the rules' order."""
SINGLE_CHECK = """

Rules of this trial, each a question about the picture:
{rules}

Judge from the description above alone; a value given as undetermined breaks no rule. Answer every rule "yes" if
the picture follows it or "no" if it breaks it.
Return JSON {{"answers":["..."]}} with one answer per rule in the rules' order."""


def check_rules(reply):
    """Return the rules of a reply, stripped. Raise ValueError unless they are MIN_RULES to MAX_RULES distinct texts."""
    rules = reply["rules"]
    if not isinstance(rules, list) or not MIN_RULES <= len(rules) <= MAX_RULES:
        raise ValueError(f"expected a list of {MIN_RULES} to {MAX_RULES} rules")
    if not all(isinstance(rule, str) and rule.strip() for rule in rules):
        raise ValueError("each rule must be nonempty text")
    rules = [rule.strip() for rule in rules]
    if len(set(rules)) != len(rules):
        raise ValueError("each rule must be different")
    return rules


def _answers(answers, rules):
    if not isinstance(answers, list) or len(answers) != len(rules) or any(answer not in ANSWERS for answer in answers):
        raise ValueError(f'expected one answer per rule ({len(rules)}), each "yes" or "no"')
    return answers


def check_answers(reply, rules, pictures):
    """Return the stated answers of a check reply: one list per step (several pictures) or one list (one picture),
    each with one "yes" or "no" per rule. Raise ValueError for an invalid reply."""
    if pictures == 1:
        return _answers(reply["answers"], rules)
    steps = reply["steps"]
    if not isinstance(steps, list) or len(steps) != pictures - 1:
        raise ValueError(f"expected one item per step, {pictures - 1} in all")
    checked = []
    for t, step in enumerate(steps):
        if not isinstance(step, dict) or step.keys() != {"from", "to", "answers"}:
            raise ValueError("each step needs exactly from, to and answers")
        if type(step["from"]) is not int or type(step["to"]) is not int or (step["from"], step["to"]) != (t, t + 1):
            raise ValueError(f"step {t + 1} must go from picture {t} to picture {t + 1}")
        checked.append(_answers(step["answers"], rules))
    return checked


def rules_prompt(prefix, environment, pictures):
    """Return the rules request: the instruction text prefix, the trial's environment and the task."""
    task = SINGLE_RULES if pictures == 1 else SEVERAL_RULES
    return join(prefix, environment + task.format(low=MIN_RULES, high=MAX_RULES))


def check_prompt(rules, text, pictures):
    """Return the check request, text only: one reading's text, the numbered rules and the task."""
    listed = "\n".join(f"{number}. {rule}" for number, rule in enumerate(rules, 1))
    if pictures == 1:
        return text + SINGLE_CHECK.format(rules=listed)
    return text + SEVERAL_CHECK.format(rules=listed, last=pictures - 1, before=pictures - 2)


def request_rules(client, prefix, environment, pictures, position):
    """Ask for the rules of one trial at position (task and trial). Return the rules and an error or None."""
    return thinking_json(client, rules_prompt(prefix, environment, pictures), ("rules",), RULE_CHECK_THINKING_BUDGET,
                         check_rules, "rules", MAX_OUTPUT_TOKENS,
                         position=dict(position, stage="rule_check", request="rules"))


def request_check(client, rules, text, pictures, position):
    """Ask for one reading's answers to the rules at position (task, trial, format and reading). Return the answers
    and an error or None."""
    return thinking_json(client, check_prompt(rules, text, pictures), ("answers",) if pictures == 1 else ("steps",),
                         RULE_CHECK_THINKING_BUDGET, lambda reply: check_answers(reply, rules, pictures), "rule-check",
                         MAX_OUTPUT_TOKENS, position=dict(position, stage="rule_check", request="answers"))


def check_trials(client, ids, headers, environments, readings, indices, pictures, failures, position):
    """Run the rule check on every trial with an environment and every reading of it, at position (the task) with
    each trial and reading.

    headers hold the instruction text, environments the trial's environment (None without one), readings the
    reading texts by format, indices each reading's index in run_task by format (its position's reading and its
    reading_index in failures), pictures the number of pictures. Return one record per trial: its rules (or None)
    with the reason, and by format each reading's answers with v (the number of "no") and n (of answers), or
    the reason it has none. Trials without rules (no_rules) and readings without answers (invalid_rule_check)
    are recorded in failures.
    """
    def rules_of(i):
        if environments[i] is None:
            return None, "the trial has no environment"
        return request_rules(client, headers[i], environments[i], pictures[i], dict(position, trial=ids[i]))

    def check(job):
        i, name, j = job
        return request_check(client, rules[i][0], readings[i][name][j], pictures[i],
                             dict(position, trial=ids[i], format=name, reading=indices[i][name][j]))

    rules = ordered_map(client, rules_of, range(len(ids)))
    jobs = [(i, name, j) for i, (found, _) in enumerate(rules) if found is not None
            for name, texts in readings[i].items() for j in range(len(texts))]
    replies = dict(zip(jobs, ordered_map(client, check, jobs), strict=True))
    records = []
    for i, (t, (found, error)) in enumerate(zip(ids, rules, strict=True)):
        if found is None:
            failures.append(dict(kind="no_rules", trial=t, reason=error))
        checked = {}
        for name, texts in readings[i].items():
            checked[name] = []
            for j in range(len(texts)):
                answers, reason = replies[i, name, j] if found is not None else (None, "the trial has no rules")
                if answers is None:
                    if found is not None:
                        failures.append(dict(kind="invalid_rule_check", trial=t, candidate=name,
                                             reading_index=indices[i][name][j], reason=reason))
                    checked[name].append(dict(answers=None, error=reason, broken=None, answered=None))
                    continue
                flat = answers if pictures[i] == 1 else [answer for step in answers for answer in step]
                checked[name].append(dict(answers=answers, error=None, broken=flat.count("no"), answered=len(flat)))
        records.append(dict(id=t, rules=found, error=error, readings=checked))
    return records
