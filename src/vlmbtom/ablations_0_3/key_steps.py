"""The agent's key steps in a reading, now used only to write the rule check's trial environment.

The main model's likelihood does not use key steps (readouts/likelihood.py asks about the whole behaviour). The rule check
(an ablation of component 2) writes a trial's rules from its environment: the reading text before the agent acts
(situation.environment), from the first reading whose key-step reply is valid, leaving out the objects and entries
that reply names as showing the agent's action. trial_environments asks for those replies only when the rule check
is run.
"""
from vlmbtom.readouts.bayesian import thinking_json
from vlmbtom.representation.format_choice.situation import environment
from vlmbtom.vlm.client import MAX_OUTPUT_TOKENS, join, ordered_map

MAX_KEY_STEPS = 3
# Thinking tokens for the key-step reply, as set with the key-step design and as on the main model (the reply room
# after thinking is the service's maximum, MAX_OUTPUT_TOKENS).
KEY_STEPS_THINKING_BUDGET = 3000
REPLY_KEYS = ("steps", "reveals_action")
SINGLE_PICTURE = "There is one picture, numbered 0. It shows the outcome of one move, so give at most one step, in picture 0."
SEVERAL_PICTURES = ("Pictures are numbered from 0 to {last}. Picture 0 shows the situation before any move, "
                    "so a move first shows in picture 1 or later.")
KEY_STEPS = """

The agent is {agent}. The instructions allow these moves:
{moves}
{pictures}
1. Name at most three key steps: the moves of {agent} that best reveal the mental state of {agent}. For each give
"picture", the number of the picture in which the move first shows; "move", the move made; and "alternatives",
the other listed moves that were possible at that point. Name moves exactly as listed. If the reading does not
show the moves of {agent}, give no steps.
2. In "reveals_action", list the exact names of the objects and entries whose recognition, definition or value
shows a move of {agent} or what it changed, for example a drawn path, an arrow, a route, a choice made or a final
state. An entry recorded per picture counts only if its value at the first picture shows this.
Return JSON {{"steps":[{{"picture":1,"move":"...","alternatives":["..."]}}],"reveals_action":["..."]}}."""


def check_reply(reply, candidate, moves, pictures):
    """Return the key steps in picture order and the revealing names. Raise ValueError for an invalid reply.

    pictures is the number of frames in the trial. A single-picture trial has at most one step, in picture 0.
    """
    steps, revealing = reply["steps"], reply["reveals_action"]
    names = {item["name"] for item in (*candidate.get("objects", []), *candidate["entries"])}
    if not isinstance(revealing, list) or not all(isinstance(name, str) for name in revealing):
        raise ValueError("reveals_action must be a list of names")
    unknown = sorted(set(revealing) - names)
    if unknown:
        raise ValueError("reveals_action names no object or entry: " + ", ".join(unknown))
    if not isinstance(steps, list) or len(steps) > (1 if pictures == 1 else MAX_KEY_STEPS):
        raise ValueError(f"expected a list of at most {1 if pictures == 1 else MAX_KEY_STEPS} steps")
    checked = []
    for step in steps:
        if not isinstance(step, dict) or step.keys() != {"picture", "move", "alternatives"}:
            raise ValueError("each step needs exactly picture, move and alternatives")
        picture, move, alternatives = step["picture"], step["move"], step["alternatives"]
        first = 0 if pictures == 1 else 1
        if type(picture) is not int or not first <= picture < pictures:
            raise ValueError(f"picture must be an integer from {first} to {pictures - 1}")
        if move not in moves:
            raise ValueError(f"move must be one of the listed moves, received {move!r}")
        if (not isinstance(alternatives, list) or not alternatives or not all(isinstance(o, str) for o in alternatives)
                or len(set(alternatives)) != len(alternatives) or any(o not in moves or o == move for o in alternatives)):
            raise ValueError("alternatives must be distinct listed moves other than the move made")
        checked.append(dict(picture=picture, move=move,
                            options=[option for option in moves if option == move or option in alternatives]))
    if len({step["picture"] for step in checked}) != len(checked):
        raise ValueError("each step needs its own picture")
    return sorted(checked, key=lambda step: step["picture"]), list(dict.fromkeys(revealing))


def request_steps(client, prefix, text, candidate, agent, moves, pictures, position):
    """Ask for the key steps of one reading text after the instruction text prefix.

    pictures counts the trial's frames. The request is the stage "key_steps" at position (task, trial, format and
    reading). Return (steps, revealing names) and an error or None.
    """
    numbering = SINGLE_PICTURE if pictures == 1 else SEVERAL_PICTURES.format(last=pictures - 1)
    prompt = join(prefix, text + KEY_STEPS.format(
        agent=agent, moves="\n".join(f"- {move}" for move in moves), pictures=numbering))
    return thinking_json(client, prompt, REPLY_KEYS, KEY_STEPS_THINKING_BUDGET,
                         lambda reply: check_reply(reply, candidate, moves, pictures), "key-step", MAX_OUTPUT_TOKENS,
                         position=dict(position, stage="key_steps"))


def trial_environments(client, ids, headers, names, order, readings, indices, records, formats, agent, moves, noun,
                       pictures, failures, position):
    """Return each trial's environment for the rule check, or None with a no_environment failure.

    For every trial, ask for the key steps of its readings (formats in order, among names) and describe the
    environment from the first reading with a valid reply. readings, records and formats hold, per trial, the
    reading texts, records and format by format name; indices holds each reading's index in run_task, with which its
    key steps are asked at position (which names the task), the trial and the format.
    """
    jobs = [(name, i, j) for name in names for i in range(len(ids)) for j in range(len(readings[i][name]))]

    def ask(job):
        name, i, j = job
        return request_steps(client, headers[i], readings[i][name][j], formats[i][name], agent, moves, pictures[i],
                             dict(position, trial=ids[i], format=name, reading=indices[i][name][j]))

    replies = dict(zip(jobs, ordered_map(client, ask, jobs), strict=True))
    result = []
    for i, t in enumerate(ids):
        source = next(((name, j) for name in order if name in names for j in range(len(readings[i][name]))
                       if replies[name, i, j][1] is None), None)
        if source is None:
            failures.append(dict(kind="no_environment", trial=t, method="rule_check",
                                 reason="no reading with valid key steps"))
            result.append(None)
            continue
        name, j = source
        (_, revealing), _ = replies[name, i, j]
        result.append(environment(records[i][name][j], formats[i][name], noun, agent, revealing, pictures[i]))
    return result
