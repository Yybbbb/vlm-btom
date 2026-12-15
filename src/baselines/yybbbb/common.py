"""What every VLM-alone baseline shares: the questions as participants saw them, each item's scale with the
participants' labels, the written-answer wording and its check."""
import json
import math
import time

from vlmbtom.commands import new_run_name
from vlmbtom.vlm.client import Picture, option_orders

QUESTIONS = "\n\nParticipants answered these questions about what they saw:\n\n{items}\n\n"
ANSWER = ('Answer every item on its scale. Return JSON {"answers":[{"item":1,"answer":0}]} with one entry per item, '
          "in item order.")
SCALE = "Write a whole number from {low} to {high}: {ends}."
TASK_ORDER = ("aboody1", "aboody2", "wu1", "wu2", "baker1")
NAMES = {"aboody1": "Aboody 寻蛋", "aboody2": "Aboody 海盗", "wu1": "Wu 1", "wu2": "Wu 2", "baker1": "Baker 餐车"}
MAIN = "format_choice/all_formats_mixed/bayesian"  # the main model's series (gamma = 1, joint written likelihood)
REFUSED = ("HTTP 401", "HTTP 403")


def number(value):
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def scale_line(query):
    """Return the item's scale: its range and the labels participants saw at the ends (and the middle)."""
    low, high = query["min"], query["max"]
    ends = [f'{number(low)} means "{query["low_label"]}"']
    if query.get("mid_label"):
        ends.append(f'{number((low + high) / 2)} means "{query["mid_label"]}"')
    ends.append(f'{number(high)} means "{query["high_label"]}"')
    return SCALE.format(low=number(low), high=number(high), ends=", ".join(ends[:-1]) + " and " + ends[-1])


def trial_questions(data, trial):
    """Return the trial's queries and groups as participants saw them."""
    queries = trial.get("queries", data["queries"])
    groups = trial.get("groups", data.get("groups", []))
    displayed = trial.get("displayed_query")
    if displayed:  # Wu: the trial's own question and slider labels (Wu 2 names the players)
        if len(queries) != 1 or displayed["tag"] != queries[0]["tag"]:
            raise ValueError("a displayed question replaces the task's single question")
        low, middle, high = displayed["labels"]
        queries = [dict(queries[0], prompt=displayed["prompt"], low_label=low, mid_label=middle, high_label=high)]
    return queries, groups


def layout(queries, groups, rotation):
    """Return the written question text and the tags in item order. Rotation 0 lists every group's options as
    participants saw them; rotation r shifts them cyclically by r places (option_orders)."""
    by_tag = {q["tag"]: q for q in queries}
    grouped = {tag for group in groups for tag in group["tags"]}
    lines, order = [], []

    def item(tag, text):
        order.append(tag)
        lines.append(f"[{len(order)}] {text}\n    {scale_line(by_tag[tag])}")

    for query in queries:
        if query["tag"] not in grouped:
            item(query["tag"], query["prompt"])
    heads = [group["question"].split("\n", 1) for group in groups]
    shared = len(groups) > 1 and all(len(h) == 2 for h in heads) and len({h[0] for h in heads}) == 1
    if shared:  # Baker: one heading over the numbered questions, as on the participants' page
        lines.append(heads[0][0])
    for group, head in zip(groups, heads):
        lines.append(head[1] if shared else group["question"])
        orders = option_orders(group["tags"], len(group["tags"]))
        for tag in orders[rotation % len(orders)]:
            item(tag, group["options"][tag])
    return "\n".join(lines), order


def check(reply, order, scales):
    """Return {tag: answer} for a reply answering every item on its scale. Raise KeyError, TypeError or ValueError."""
    rows = reply["answers"]
    if not isinstance(rows, list):
        raise ValueError("answers must be a list")
    values = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"item", "answer"}:
            raise ValueError("each entry needs exactly item and answer")
        item, answer = row["item"], row["answer"]
        if type(item) is not int or not 1 <= item <= len(order):
            raise ValueError(f"item must be a whole number from 1 to {len(order)}")
        if item in values:
            raise ValueError(f"item {item} is answered twice")
        if type(answer) not in (int, float) or not math.isfinite(answer):
            raise ValueError(f"item {item}: the answer must be a number")
        low, high = scales[order[item - 1]]
        if not low <= answer <= high:
            raise ValueError(f"item {item}: the answer must be from {number(low)} to {number(high)}")
        values[item] = answer
    missing = [i for i in range(1, len(order) + 1) if i not in values]
    if missing:
        raise ValueError(f"no answer for items {missing}")
    return {order[i - 1]: float(value) for i, value in values.items()}


def take_run(args):
    """Return (args without --run NAME, the run name). The name is NAME, else a new one (new_run_name); as in the
    package's commands, the reply cache answers only a run resumed under its earlier name."""
    args = list(args)
    if "--run" not in args:
        return args, new_run_name()
    at = args.index("--run")
    if at + 1 >= len(args) or not args[at + 1].strip() or args[at + 1].startswith("--"):
        raise SystemExit("--run needs a run name")
    return args[:at] + args[at + 2:], args[at + 1]


def readable(prompt):
    """Return a prompt as text, each picture shown by its label."""
    return "".join(f"<picture: {piece.label}>" if isinstance(piece, Picture) else piece for piece in prompt)


def say(message):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {message}", flush=True)


def load(path):
    return json.loads(path.read_text()) if path.exists() else None
