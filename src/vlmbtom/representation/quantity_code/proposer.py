"""Propose quantities and validate their implementations on development scenes."""

import json
import keyword
from ...vlm.client import DEFAULT_SEED, DEFAULT_TEMPERATURE, SAMPLING_TEMPERATURE
from .execution import execute

MIN_QUANTITIES = 1
MAX_QUANTITIES = 8
MAX_ATTEMPTS = 3
PROPOSAL_BUDGETS = (8000, 2500)
IMPLEMENTATION_BUDGETS = (2500, 1500)


def parse_quantities(raw):
    """Parse raw JSON, validate its schema and return the ordered quantity descriptions."""
    reply = json.loads(raw)
    quantities = reply.get("quantities") if isinstance(reply, dict) else None
    if not isinstance(quantities, list) or not MIN_QUANTITIES <= len(quantities) <= MAX_QUANTITIES:
        raise ValueError("expected one to eight quantities")
    names = set()
    for quantity in quantities:
        if not isinstance(quantity, dict) or not all(
            isinstance(quantity.get(k), str) and quantity[k].strip()
            for k in ("name", "meaning", "how")
        ):
            raise ValueError("invalid quantity fields")
        name = quantity["name"]
        if not name.isidentifier() or keyword.iskeyword(name) or name in names:
            raise ValueError("invalid or repeated name")
        names.add(name)
    return quantities


PROPOSAL = """After {viewing} each {stimulus} they answered the {clause}.

We want a program to answer the same {noun}. A scene reader has already turned each {stimulus} into a World object:

{api}

First think about how a person would answer the {noun} from what they {view}. Then list the quantities that should be computed from a World in order to answer {pronoun}. Each quantity is a single number or a single true/false value for the whole {episode}. A quantity must describe what happened or what was possible in the {episode}; it must not itself be an answer to the {noun}. Include only quantities that matter for the {noun}, at most {max_quantities}.

Reply as JSON with exactly these keys:
{"reasoning": "...", "quantities": [{"name": "a_snake_case_name", "meaning": "one sentence saying what it measures", "how": "one or two sentences saying how to compute it from the World"}]}"""
IMPLEMENT = """After {viewing} each {stimulus} they answered the {clause}.

A scene reader has turned each {stimulus} into a World object:

{api}

Write a Python function that computes this quantity for one {episode}:
name: {name}
meaning: {meaning}
how: {how}

The function must be named {name}, take the World as its only argument, and return a number, True or False, or None if the quantity is undefined for the {episode}. Use only the attributes and methods shown above and plain Python. You may import math, itertools and collections, and nothing else. Do not write comments or a docstring.

Reply as JSON with exactly this key:
{"code": "the complete function as a string"}"""
NOTES = "\n\nYou have already thought about this. These are your notes, which were cut off:\n\n<notes>\n{}\n</notes>\n\nNow give the final reply in the JSON format described above, based on your notes."


REPAIR = "\n\nYour previous function was:\n\n```python\n{code}\n```\n\nIt did not pass:\n{error}\nWrite a corrected function and reply in the same JSON format."


def render(template, instructions, queries, module, scenes, groups=()):
    """Return template filled with instructions, queries organized by groups, module vocabulary and the interface for scenes."""
    plural = len(queries) > 1
    noun = "questions" if plural else "question"
    lines = []
    grouped = {tag: group for group in groups for tag in group["tags"]}
    for query in queries:
        group = grouped.get(query["tag"]) if grouped else None
        if group and query["tag"] != group["tags"][0]:
            continue
        index = len(lines) + 1
        prompt = group["question"] if group else query["prompt"]
        line = '"' + (" ".join(prompt.splitlines()) if plural else prompt) + '"'
        low, high = query["low_label"], query["high_label"]
        if group:
            rows = ", ".join(f'"{group["options"][tag]}"' for tag in group["tags"])
            line += f" for each of {rows},"
        if plural or group:
            line = f"{index}. {line}"
            if group or not (low in prompt and high in prompt):
                line += f' from {query["min"]} ("{low}")'
                if query.get("mid_label"):
                    middle = (query["min"] + query["max"]) / 2
                    line += f' through {middle:g} ("{query["mid_label"]}")'
                line += f' to {query["max"]} ("{high}")'
        elif template == PROPOSAL and not (low in prompt and high in prompt):
            line += f' on a slider from "{low}"'
            if query.get("mid_label"):
                line += f' through "{query["mid_label"]}"'
            line += f' to "{high}"'
        lines.append(line)
    clause = noun + ("\n" if plural else " ") + "\n".join(lines)
    slots = dict(module.WORDS, max_quantities=str(MAX_QUANTITIES), noun=noun, clause=clause, api=module.interface(scenes),
                 pronoun="them" if plural else "it")
    for key, value in slots.items():
        template = template.replace("{" + key + "}", value)
    return instructions + template


def request_json(client, prompt, budgets, seed, *, failures, proposal=False):
    """Ask client for prompt with budgets and seed. Validate proposal or code JSON, log failures and return a reply or None."""
    for index, budget in enumerate(budgets):
        params = dict(
            temperature=SAMPLING_TEMPERATURE if seed != DEFAULT_SEED and index == 0 else DEFAULT_TEMPERATURE,
            seed=DEFAULT_SEED if index else seed,
            max_tokens=budget,
            response_format={"type": "json_object"},
        )
        if index == 0:
            params["enable_thinking"] = True
            params["thinking_budget"] = budget
        choice = client.chat([dict(role="user", content=prompt)], **params)["choices"][
            0
        ]
        if choice["finish_reason"] == "stop":
            try:
                raw = choice["message"]["content"]
                if proposal:
                    return {"quantities": parse_quantities(raw)}
                obj = json.loads(raw)
                if (
                    isinstance(obj, dict)
                    and set(obj) == {"code"}
                    and isinstance(obj["code"], str)
                ):
                    return obj
            except (ValueError, TypeError) as error:
                failures.append(dict(kind="invalid_reply", reason=str(error)))
            else:
                failures.append(dict(kind="invalid_reply", reason="missing code string"))
        else:
            failures.append(dict(kind="incomplete_reply", reason=choice["finish_reason"]))
        prompt += NOTES.format(choice["message"].get("reasoning_content") or "")
    return None


def implementation_error(code, name, scenes, module):
    """Return the first validation error for code implementing name on module scenes, or None."""
    if code is None:
        return 'Your reply was cut off or was not JSON with the key "code". Write a shorter function.'
    values, errors = execute(code, name, scenes, module.__name__, independent=False)
    for error in errors:
        if error:
            return error
    if all(value is None for value in values):
        return f"It returned None for every one of the {len(scenes)} {module.WORDS['episode']}s."
    booleans = [value for value in values if isinstance(value, bool)]
    numbers = [value for value in values if type(value) in (int, float)]
    if booleans and numbers:
        return f"It returned true/false for some episodes and numbers for others (for example {str(booleans[0]).lower()} and {numbers[0]:.3g}); it must return one kind of value."
    return None


def implement(client, template, item, module, scenes, failures):
    """Use client and template to implement item for module scenes. Log failures and return the accepted quantity or None."""
    prompt = template
    for key in ("name", "meaning", "how"):
        prompt = prompt.replace("{" + key + "}", item[key])
    current = prompt
    for attempt in range(1, MAX_ATTEMPTS + 1):
        reply = request_json(client, current, IMPLEMENTATION_BUDGETS, DEFAULT_SEED, failures=failures)
        code = reply["code"] if reply else None
        error = implementation_error(code, item["name"], scenes, module)
        if error is None:
            return dict(name=item["name"], meaning=item["meaning"], code=code)
        failures.append(dict(kind="implementation_failure", name=item["name"], attempt=attempt, reason=error))
        current = prompt + REPAIR.format(code=code or "(no usable reply)", error=error)
    failures.append(dict(kind="dropped_quantity", name=item["name"], reason=error))
    return None


def generate(client, header, scenes, seed, queries, module, failures, groups=()):
    """Return quantities sampled by client with header, queries, groups and seed, validated on module scenes. Log failures."""
    reply = request_json(client, render(PROPOSAL, header, queries, module, scenes, groups),
                         PROPOSAL_BUDGETS, seed, failures=failures, proposal=True)
    if reply is None:
        failures.append(dict(kind="failed_proposal", reason="no valid proposal after finalization"))
        return []
    template = render(IMPLEMENT, header, queries, module, scenes, groups)
    quantities = []
    for item in reply["quantities"]:
        quantity = implement(client, template, item, module, scenes, failures)
        if quantity is not None:
            quantities.append(quantity)
    return quantities
