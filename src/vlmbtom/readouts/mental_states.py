"""Components 4-5 and the state scores, once per task.

4. Variables and levels: one request, text only (the instruction text and the questions, no pictures and no
   readings), thinking off. The VLM lists the variables of the agent's mental state and the levels of each; the
   prompt asks that the variables decide every question's answer and that every level be a state the agent itself
   could be in (not the participant's uncertainty, not the scale labels). Code adds no rule about what they mean.
   Code enumerates every combination of levels, one per variable, as a state.
5. Priors: per variable, the VLM writes for each level the share of this experiment's trials in which the agent is at
   that level, before any behaviour is seen: whole-number percentages of at least 1 that add up to 100. Text only
   (the instruction text), PRIOR_RUNS runs (repeats 0, 1, 2, sent with seeds 0, 1, 2); check_prior rejects a reply
   that misses a level, gives a level less than 1 or more than 99, or does not add up to 100 (within
   PERCENT_TOLERANCE), and asks again. Each run is normalized and the runs are averaged. Option probabilities are not
   read: one question over all levels put nearly all mass on one level (pilot, 2026-12-02).
   A state's prior is the product of its levels' probabilities, normalized over the states.
   State scores: given the variables and levels, the VLM says which variables each question asks about (one, or two
   jointly) and writes each level's (or each combination's) answer on the question's scale; text only, thinking off,
   SCORE_RUNS runs (repeats 0, 1, 2, sent with seeds 0, 1, 2). Code looks up every state's answer in each valid run and
   averages over the runs.
   Code only checks the order of the scores (check_scores) and lists what it finds for a person to read; it corrects
   nothing.

The result is archived per model and task (prepare): a later run reads the archive instead of asking again, and
refuses an archive made from other prompts. Every request is asked at the task's position with its stage
("variables", "prior", "state_scores" or "probability_score"), its repeat where it has repeats, and its attempt.
Seeds are the main model's: repeat k is sent with seed k (each of its attempts), every other request with seed 0.
"""
import hashlib
import itertools
import json
import math

from ..inference import normalize
from ..results import save
from ..vlm.client import OPTION_ROTATIONS, TransportFailure, join, ordered_map

ATTEMPTS = 3
# Structural bounds, set well above what the five tasks need (the plan's examples): Wu one variable of 2 levels
# (help, hinder); Aboody 1 and 2 two variables of about 4 levels each (16 states, 25 with 5 levels each); Baker 1 a
# full ranking of the three trucks (6 levels) and the belief behind the wall (3 levels), 18 states. Every state gets
# one likelihood request per reading and option order (at most 15 x 2 per trial), so the enumeration is bounded.
MAX_VARIABLES = 4
MIN_LEVELS = 2
MAX_LEVELS = 10
MAX_STATES = 48
MAX_SCORED_VARIABLES = 2
PRIOR_RUNS = 3
SCORE_RUNS = 3
VARIABLES_OUTPUT_TOKENS = 2048
PRIOR_OUTPUT_TOKENS = 1024
# A prior reply's percentages may add up to 100 give or take this much (rounding, e.g. 33.3 x 3).
PERCENT_TOLERANCE = 0.5
SCORES_OUTPUT_TOKENS = 8192
ARCHIVE_VERSION = 2

QUESTIONS = "\n\nThe questions participants answered, with their scales:\n{questions}"
VARIABLES = """

The agent is {agent}. List the variables of the mental state of {agent} that the questions ask about, and the levels
of each variable. The levels of one variable are mutually exclusive and exactly one of them holds. Every combination
of levels, one level per variable, is one possible mental state of {agent}.
The variables must decide the answer to every question: in any combination of levels, wherever the things that the
questions ask about could rank differently, the variables must tell them apart. For example, list a full ranking of
the options rather than only the top one.
Describe each variable in one sentence with {agent} as the subject, and each level in a few words. Do not describe
the participant or how a participant reads the scene.
Each level must be a state that {agent} itself could be in, described concretely: for a belief, what {agent} believes
is the case; for a desire, what {agent} wants; for knowledge, what {agent} knows. Do not add a level for the
participant's uncertainty (such as "unsure"), do not describe how the ratings could be spread over the options, and
do not copy the scale labels or scale numbers into the levels.
Set "ordered" to true when the levels run from lowest to highest in the order given, and to false otherwise.
Use at most {max_variables} variables, {min_levels} to {max_levels} levels per variable and at most {max_states}
combinations in all.
Return JSON {{"variables":[{{"name":"...","description":"...","ordered":false,"levels":["...","..."]}}]}}."""
PRIOR = """

This variable describes {agent} in the trials of this experiment: {description}
Levels: {levels}
Think of all the trials of this experiment, as the instructions above describe them, before seeing anything {agent}
does in any of them. In what share of those trials is {agent} at each level? Every listed level happens in some
trials, so give each level a whole-number percentage from 1 to 99; the percentages must add up to exactly 100.
Return JSON {{"levels":[{{"level":"...","percent":0}}]}} with one item per level, each level written exactly as
listed."""
SCORES = """

The mental state of {agent} is described by these variables, each with its levels:
{variables}

For every question above, say which variables it asks about: one variable, or two when its answer depends on both
together. Then, for every level of that variable (for two variables, for every combination of their levels), write
the answer a participant would give on that question's scale if the mental state of {agent} were certain. Write
each level exactly as listed.
Return JSON {{"questions":[{{"tag":"...","variables":["..."],"scores":[{{"levels":["..."],"score":0}}]}}]}} with one
item per question tag and, in "levels", one level per listed variable, in the order of "variables"."""
CORRECTION = "\nAttempt {attempt} failed validation ({error}). Return the corrected JSON."


class InvalidTaskStates(ValueError):
    """Component 4, 5 or the state scores failed for the task; the model has no states."""


def question_formats(queries):
    """Return the questions as the VLM sees them (tag, wording, scale and labels) and each tag's (min, max)."""
    fields = ("tag", "prompt", "min", "max", "low_label", "mid_label", "high_label", "options")
    formats = [{field: q[field] for field in fields if field in q} for q in queries]
    return formats, {q["tag"]: (q["min"], q["max"]) for q in queries}


def _text(value, what):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be nonempty text")
    return value.strip()


def _number(value, what):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    return value


def check_variables(reply):
    """Return the variables of a component 4 reply, stripped. Raise KeyError, TypeError or ValueError otherwise."""
    rows = reply["variables"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_VARIABLES:
        raise ValueError(f"expected a list of 1 to {MAX_VARIABLES} variables")
    variables, names = [], set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"name", "description", "ordered", "levels"}:
            raise ValueError("each variable needs exactly name, description, ordered and levels")
        name = _text(row["name"], "a variable name")
        if name in names:
            raise ValueError(f"duplicate variable name {name}")
        names.add(name)
        if type(row["ordered"]) is not bool:
            raise ValueError(f"ordered must be true or false for {name}")
        levels = row["levels"]
        if not isinstance(levels, list) or not MIN_LEVELS <= len(levels) <= MAX_LEVELS:
            raise ValueError(f"{name} needs {MIN_LEVELS} to {MAX_LEVELS} levels")
        levels = [_text(level, f"a level of {name}") for level in levels]
        if len(set(levels)) != len(levels):
            raise ValueError(f"the levels of {name} must be distinct")
        variables.append(dict(name=name, description=_text(row["description"], f"the description of {name}"),
                              ordered=row["ordered"], levels=levels))
    count = math.prod(len(v["levels"]) for v in variables)
    if count > MAX_STATES:
        raise ValueError(f"{count} combinations of levels; use at most {MAX_STATES}")
    return variables


def enumerate_states(variables):
    """Return every combination of levels, one per variable, as a state: its levels by variable and its text."""
    states = []
    for levels in itertools.product(*(v["levels"] for v in variables)):
        assignment = dict(zip((v["name"] for v in variables), levels, strict=True))
        text = "; ".join(f"{v['description'].rstrip('.')}: {level}" for v, level in zip(variables, levels, strict=True))
        states.append(dict(state=text, levels=assignment))
    return states


def check_prior(reply, variable):
    """Return the percentage a prior reply gives each level of variable, in the listed order. Raise KeyError,
    TypeError or ValueError unless every level has exactly one percentage from 1 to 99 and they add up to 100
    (within PERCENT_TOLERANCE)."""
    rows = reply["levels"]
    if not isinstance(rows, list):
        raise ValueError("levels must be a list")
    weights = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"level", "percent"}:
            raise ValueError("each item needs exactly level and percent")
        level = row["level"]
        if level not in variable["levels"]:
            raise ValueError(f"{level!r} is not a listed level")
        if level in weights:
            raise ValueError(f"{level!r} is listed twice")
        weight = _number(row["percent"], f"the percentage of {level!r}")
        if not 1 <= weight <= 99:
            raise ValueError(f"the percentage of {level!r} is {weight:g}; every level needs 1 to 99")
        weights[level] = weight
    missing = [level for level in variable["levels"] if level not in weights]
    if missing:
        raise ValueError(f"no percentage for {missing}")
    total = math.fsum(weights.values())
    if abs(total - 100) > PERCENT_TOLERANCE:
        raise ValueError(f"the percentages add up to {total:g}, not 100")
    return [weights[level] for level in variable["levels"]]


def variable_prior(client, header, agent, variable, position):
    """Return each level's prior probability (component 5) and the runs: the mean over PRIOR_RUNS runs of each run's
    weights normalized. Run k is asked at position (the task) with stage "prior", the variable's name and repeat k, with
    seed k.
    Raise InvalidTaskStates when every run fails validation; transport failures propagate."""
    prompt = join(header, PRIOR.format(agent=agent, description=variable["description"],
                                       levels=json.dumps(variable["levels"], ensure_ascii=False)))

    def run(repeat):
        try:
            weights, faults = _validated(client, prompt, lambda reply: check_prior(reply, variable),
                                         position=dict(position, stage="prior", variable=variable["name"],
                                                       repeat=repeat), seed=repeat,
                                         max_tokens=PRIOR_OUTPUT_TOKENS,
                                         what=f"prior of {variable['name']} (repeat {repeat})")
            return dict(repeat=repeat, weights=dict(zip(variable["levels"], weights, strict=True)), faults=faults,
                        error=None)
        except InvalidTaskStates as error:
            return dict(repeat=repeat, weights=None, faults=[], error=str(error))

    runs = ordered_map(client, run, range(PRIOR_RUNS))
    valid = [normalize([r["weights"][level] for level in variable["levels"]]) for r in runs if r["weights"]]
    if not valid:
        raise InvalidTaskStates(f"every prior run of {variable['name']} failed: "
                                + "; ".join(r["error"] for r in runs))
    return [float(sum(column) / len(valid)) for column in zip(*valid)], runs


def check_scores(reply, variables, scales):
    """Return, per question tag, the variables a state-score reply names and its score for each combination of their
    levels. Raise KeyError, TypeError or ValueError for a malformed reply."""
    by_name = {v["name"]: v for v in variables}
    rows = reply["questions"]
    if not isinstance(rows, list):
        raise ValueError("questions must be a list")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"tag", "variables", "scores"}:
            raise ValueError("each question needs exactly tag, variables and scores")
        tag = row["tag"]
        if tag not in scales:
            raise ValueError(f"unknown question tag {tag!r}")
        if tag in result:
            raise ValueError(f"question {tag} is listed twice")
        names = row["variables"]
        if (not isinstance(names, list) or not 1 <= len(names) <= MAX_SCORED_VARIABLES
                or len(set(names)) != len(names) or any(name not in by_name for name in names)):
            raise ValueError(f"{tag}: variables must be 1 to {MAX_SCORED_VARIABLES} distinct listed variable names")
        expected = set(itertools.product(*(by_name[name]["levels"] for name in names)))
        low, high = scales[tag]
        table = {}
        if not isinstance(row["scores"], list):
            raise ValueError(f"{tag}: scores must be a list")
        for item in row["scores"]:
            if not isinstance(item, dict) or item.keys() != {"levels", "score"}:
                raise ValueError(f"{tag}: each score needs exactly levels and score")
            levels = item["levels"]
            if not isinstance(levels, list) or tuple(levels) not in expected:
                raise ValueError(f"{tag}: {levels!r} is not a combination of levels of {', '.join(names)}")
            if tuple(levels) in table:
                raise ValueError(f"{tag}: {levels!r} is scored twice")
            score = _number(item["score"], f"{tag}: a score")
            if not low <= score <= high:
                raise ValueError(f"{tag}: scores must be between {low} and {high}")
            table[tuple(levels)] = score
        missing = expected - table.keys()
        if missing:
            raise ValueError(f"{tag}: no score for {sorted(map(list, missing))[:3]}")
        result[tag] = dict(variables=names, table=table)
    absent = [tag for tag in scales if tag not in result]
    if absent:
        raise ValueError(f"no scores for questions {absent}")
    return result


def _validated(client, prompt, validate, *, position, seed, max_tokens, what):
    """Ask for JSON until validate accepts the reply, ATTEMPTS times at most, attempt k at position (which names the
    stage) with attempt k, every attempt with seed. Return the value and the faults met.

    Raise InvalidTaskStates when every attempt fails; transport failures propagate."""
    request, faults = prompt, []
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return validate(client.json(request, position=dict(position, attempt=attempt), seed=seed,
                                        max_tokens=max_tokens)), faults
        except (KeyError, TypeError, ValueError) as error:
            faults.append(str(error))
            request = join(prompt, CORRECTION.format(attempt=attempt, error=error))
    raise InvalidTaskStates(f"{what} failed validation after {ATTEMPTS} attempts: {faults[-1]}")


def _monotone(values):
    steps = [b - a for a, b in zip(values, values[1:])]
    return all(s >= 0 for s in steps) or all(s <= 0 for s in steps)


def check_order(states, variables, queries, groups):
    """Return the order problems of the state scores, for a person to read; nothing is corrected.

    - ordered_variable: along an ordered variable, with the other variables fixed, a question's scores neither
      rise nor fall throughout (only where they change along it);
    - constant_question: a question has the same score in every state, so no behaviour can move its answer;
    - same_top_states: two questions of one group are highest in exactly the same states, so the group's
      options are not told apart (for example, the state that most wants K is not the highest on "wants K").
    """
    issues = []
    tags = [q["tag"] for q in queries]
    by_levels = {tuple(state["levels"][v["name"]] for v in variables): state for state in states}
    for index, variable in enumerate(variables):
        if not variable["ordered"]:
            continue
        others = [v["levels"] for k, v in enumerate(variables) if k != index]
        for tag in tags:
            for rest in itertools.product(*others):
                key = list(rest)
                values = []
                for level in variable["levels"]:
                    full = key[:index] + [level] + key[index:]
                    values.append(by_levels[tuple(full)]["answers"][tag])
                if len(set(values)) > 1 and not _monotone(values):
                    issues.append(dict(kind="ordered_variable", question=tag, variable=variable["name"],
                                       others=dict(zip([v["name"] for k, v in enumerate(variables) if k != index],
                                                       rest, strict=True)),
                                       scores=dict(zip(variable["levels"], values, strict=True))))
    for tag in tags:
        if len({state["answers"][tag] for state in states}) == 1:
            issues.append(dict(kind="constant_question", question=tag, score=states[0]["answers"][tag]))
    for group in groups:
        tops = {}
        for tag in group["tags"]:
            best = max(state["answers"][tag] for state in states)
            tops[tag] = frozenset(i for i, state in enumerate(states) if state["answers"][tag] == best)
        for first, second in itertools.combinations(group["tags"], 2):
            if tops[first] == tops[second]:
                issues.append(dict(kind="same_top_states", group=group["name"], questions=[first, second],
                                   states=[states[i]["state"] for i in sorted(tops[first])]))
    return issues


def prompts(header, queries, agent):
    """Return the component 4 prompt."""
    formats, _ = question_formats(queries)
    return join(header, QUESTIONS.format(questions=json.dumps(formats, ensure_ascii=False, indent=1))
                + VARIABLES.format(agent=agent, max_variables=MAX_VARIABLES, min_levels=MIN_LEVELS,
                                   max_levels=MAX_LEVELS, max_states=MAX_STATES))


def fingerprint(header, queries, agent):
    """Return a hash of everything the task's states are made from, to match an archive to its prompts."""
    pieces = [piece if isinstance(piece, str) else str(piece.path) for piece in prompts(header, queries, agent)]
    content = json.dumps(dict(version=ARCHIVE_VERSION, prompt=pieces, prior=PRIOR, prior_runs=PRIOR_RUNS,
                              scores=SCORES, runs=SCORE_RUNS), ensure_ascii=False)
    return hashlib.sha256(content.encode()).hexdigest()


def build(client, header, queries, groups, agent, position):
    """Run components 4-5 and the state scores for one task, asked at position (the task). Return the task's state
    record.

    Raise InvalidTaskStates when the variables or every state-score run fail validation; transport failures
    propagate as InvalidTaskStates.
    """
    formats, scales = question_formats(queries)
    shown = QUESTIONS.format(questions=json.dumps(formats, ensure_ascii=False, indent=1))
    try:
        variables, variable_faults = _validated(client, prompts(header, queries, agent), check_variables,
                                                position=dict(position, stage="variables"), seed=0,
                                                max_tokens=VARIABLES_OUTPUT_TOKENS, what="component 4 (variables)")
        states = enumerate_states(variables)
        answers = ordered_map(client, lambda v: variable_prior(client, header, agent, v, position), variables)
    except TransportFailure as error:
        raise InvalidTaskStates(f"transport failure: {error}") from None
    priors = {}
    for variable, (probabilities, runs) in zip(variables, answers, strict=True):
        priors[variable["name"]] = dict(probabilities=dict(zip(variable["levels"], probabilities, strict=True)),
                                        runs=runs)
    weights = [math.prod(priors[name]["probabilities"][level] for name, level in state["levels"].items())
               for state in states]
    for state, prior in zip(states, normalize(weights), strict=True):
        state["prior"] = float(prior)

    listing = json.dumps([dict(name=v["name"], description=v["description"], levels=v["levels"]) for v in variables],
                         ensure_ascii=False, indent=1)
    prompt = join(header, shown + SCORES.format(agent=agent, variables=listing))

    def run(repeat):
        try:
            table, faults = _validated(client, prompt, lambda reply: check_scores(reply, variables, scales),
                                       position=dict(position, stage="state_scores", repeat=repeat), seed=repeat,
                                       max_tokens=SCORES_OUTPUT_TOKENS, what=f"state scores (repeat {repeat})")
            return dict(repeat=repeat, faults=faults, questions=table, error=None)
        except (InvalidTaskStates, TransportFailure) as error:
            return dict(repeat=repeat, faults=[], questions=None, error=str(error))

    runs = ordered_map(client, run, range(SCORE_RUNS))
    valid = [r for r in runs if r["questions"] is not None]
    if not valid:
        raise InvalidTaskStates("every state-score run failed: " + "; ".join(r["error"] for r in runs))
    for state in states:
        state["answers"] = {
            tag: sum(r["questions"][tag]["table"][tuple(state["levels"][n] for n in r["questions"][tag]["variables"])]
                     for r in valid) / len(valid)
            for tag in scales}
    choices = {tag: sorted({tuple(r["questions"][tag]["variables"]) for r in valid}) for tag in scales}
    issues = check_order(states, variables, queries, groups)
    issues += [dict(kind="variables_differ_between_runs", question=tag, variables=[list(c) for c in chosen])
               for tag, chosen in choices.items() if len(chosen) > 1]
    issues += [dict(kind="failed_score_run", repeat=r["repeat"], reason=r["error"]) for r in runs if r["error"]]
    saved_runs = [dict(r, questions=None if r["questions"] is None else {
        tag: dict(variables=q["variables"], scores=[dict(levels=list(k), score=v) for k, v in q["table"].items()])
        for tag, q in r["questions"].items()}) for r in runs]
    return dict(variables=variables, variable_faults=variable_faults, priors=priors, score_runs=saved_runs,
                states=states, checks=issues)


def prepare(client, header, queries, groups, agent, archive, position):
    """Return the task's state record from archive, or build it (build, asked at position, the task) and archive it.

    Raise ValueError when the archive was made from other prompts: delete it to ask again.
    """
    stamp = fingerprint(header, queries, agent)
    if archive.is_file():
        saved = json.loads(archive.read_text())
        if saved.get("fingerprint") != stamp:
            raise ValueError(f"{archive} was made from other prompts or questions; delete it to ask again")
        return saved
    record = dict(fingerprint=stamp, agent=agent, **build(client, header, queries, groups, agent, position))
    save(archive, record)
    return record


PROBABILITY_SCORE = "\n\nSuppose this is true of {agent}: {state}\n\n{question}"
UNCOVERED = "option letters missing from the top log probabilities; answer missing"


def probability_scores(client, header, queries, states, agent, position):
    """The state scores' control: each state's answer to each question read from option probabilities.

    One option question per state and question, text only (the instruction text, the state and the question),
    thinking off, the high end and the low end as options in both orders, asked at position (the task) with stage
    "probability_score", the state's index and the question's tag; the answer is
    min + (max - min) * P(high end). Return each state's answers ({tag: answer}, None where missing) and the
    issues met (a transport failure, or an option letter outside the top log probabilities).
    """
    jobs = [(index, query) for index in range(len(states)) for query in queries]

    def ask(job):
        index, query = job
        options = query.get("options", [query["high_label"], query["low_label"]])
        text = PROBABILITY_SCORE.format(agent=agent, state=states[index]["state"], question=query["prompt"])
        try:
            scores = client.score_options(join(header, text), options, rotations=OPTION_ROTATIONS,
                                          position=dict(position, stage="probability_score", state=index,
                                                        question=query["tag"]))
        except TransportFailure as error:
            return None, dict(reason=f"transport failure: {error}")
        if not scores.covered:
            return None, dict(reason=UNCOVERED, mass=scores.mass, missing_options=scores.missing_options)
        return query["min"] + (query["max"] - query["min"]) * scores.probs[0], None

    answers = [{} for _ in states]
    issues = []
    for (index, query), (value, issue) in zip(jobs, ordered_map(client, ask, jobs), strict=True):
        answers[index][query["tag"]] = value
        if issue is not None:
            issues.append(dict(issue, state=states[index]["state"], question=query["tag"]))
    return answers, issues
