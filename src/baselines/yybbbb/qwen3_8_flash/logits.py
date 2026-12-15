"""Letter probabilities: each item between the two ends of its scale, in both orders; with thinking, read in two
steps (the model's reasoning first, then one token after it with thinking off)."""
import math

from vlmbtom.vlm.client import LETTER_ONLY, TOP_LOGPROBS, TransportFailure, message_content, ordered_map

from ..common import readable, trial_questions
from .questions import LETTERS, binary_items, letter_request, normalize_groups, shown_for

ORDERS = 2  # A = high end, then A = low end
THOUGHT_ANSWER_TOKENS = 16  # thinking step 1: the reply after thinking, which is not read
THOUGHT_SEEDS = 3  # thinking: step-1 samples tried when neither letter is among the top log probabilities


def letter_weights(reply):
    """Return each letter's weight and the letters missing from the top log probabilities of the first token, by the
    package's rule (client.score_options). Raise ValueError when the reply has no log probabilities."""
    entries = (reply["choices"][0].get("logprobs") or {}).get("content") or []
    alternatives = entries[0].get("top_logprobs") if entries else None
    if not alternatives:
        raise ValueError("the reply has no log probabilities")
    best = {}
    for alternative in alternatives:
        token = alternative["token"].strip()
        best[token] = max(best.get(token, -math.inf), alternative["logprob"])
    returned = [math.exp(a["logprob"]) for a in alternatives]
    missing = [letter for letter in LETTERS if letter not in best]
    share = min(min(returned), max(0, 1 - math.fsum(returned)) / len(missing)) if missing else 0
    weights = [math.exp(best[letter]) if letter in best else share for letter in LETTERS]
    top = [(a["token"], round(a["logprob"], 4)) for a in alternatives]
    return weights, missing, top


def read_letters(client, prompt, thinking, position):
    """Return the letter weights of prompt, with thinking read in two steps, and what the read used. Each ask is at
    position plus its seed and step (reasoning, letter)."""
    messages = [{"role": "system", "content": LETTER_ONLY}, {"role": "user", "content": message_content(prompt)}]
    record = {}
    for seed in range(THOUGHT_SEEDS if thinking else 1):
        asked = messages
        if thinking:
            first = client.chat(messages, position=dict(position, seed=seed, step="reasoning"), enable_thinking=True,
                                max_tokens=THOUGHT_ANSWER_TOKENS, seed=seed)
            message = first["choices"][0]["message"]
            reasoning = (message.get("reasoning_content") or "").strip()
            record = dict(seed=seed, thought_reply=(message.get("content") or "").strip()[:40],
                          reasoning_tokens=((first.get("usage") or {}).get("completion_tokens_details") or {})
                          .get("reasoning_tokens"), finish=first["choices"][0].get("finish_reason"))
            asked = messages + [{"role": "assistant", "content": f"<think>\n{reasoning}\n</think>\n\n", "partial": True}]
        reply = client.chat(asked, position=dict(position, seed=seed, step="letter"), enable_thinking=False,
                            max_tokens=1, logprobs=True, top_logprobs=TOP_LOGPROBS)
        weights, missing, top = letter_weights(reply)
        if len(missing) < len(LETTERS):
            break
    return weights, dict(record, missing=missing, top=top)


def run_logits(client, config, data, prefix, thinking):
    trials = data["trials"]
    plans = []
    for trial in trials:
        queries, groups = trial_questions(data, trial)
        plans.append((queries, groups, binary_items(queries, groups)))

    def job(item):
        index, k, flip = item
        tag, question, high, low, _ = plans[index][2][k]
        options = [low, high] if flip else [high, low]
        prompt = letter_request(prefix, shown_for(config, trials[index]), question, options)
        position = dict(stage="baseline/letters", trial=str(trials[index]["id"]), item=tag,
                        order="low first" if flip else "high first")
        try:
            weights, record = read_letters(client, prompt, thinking, position)
        except (TransportFailure, ValueError) as error:
            return dict(tag=tag, order="low first" if flip else "high first", p_high=None, error=str(error))
        p_high = weights[options.index(high)] / sum(weights) if sum(weights) > 0 else 0.5
        return dict(tag=tag, order="low first" if flip else "high first", p_high=p_high, **record)

    # Pass-major order (every trial's first read, then every trial's second, ...), so a trial's reads are spread out in
    # time and find its long prefix in the service's cache.
    passes = max(len(plan[2]) for plan in plans)
    jobs = [(i, k, flip) for k in range(passes) for flip in range(ORDERS) for i, plan in enumerate(plans)
            if k < len(plan[2])]
    results = dict(zip(jobs, ordered_map(client, job, jobs)))
    records, rows, failures = [], [], []
    for index, trial in enumerate(trials):
        queries, groups, items = plans[index]
        reads = [results[(index, k, flip)] for k in range(len(items)) for flip in range(ORDERS)]
        notes = []
        if all(r["p_high"] is not None for r in reads):
            values = {}
            for k, (tag, _, _, _, (low, high)) in enumerate(items):
                p = sum(results[(index, k, flip)]["p_high"] for flip in range(ORDERS)) / ORDERS
                values[tag] = low + (high - low) * p
            rating = normalize_groups(values, queries, groups, notes)
        else:
            rating = dict.fromkeys(q["tag"] for q in queries)
        records.append(dict(id=trial["id"], reads=reads, rating=rating, notes=notes))
        rows.append({q["tag"]: rating[q["tag"]] for q in data["queries"]})
        for r in reads:
            if r["p_high"] is None:
                failures.append(dict(kind="no_answer", trial=trial["id"], tag=r["tag"], order=r["order"],
                                     reason=r["error"]))
            elif len(r["missing"]) == len(LETTERS):
                failures.append(dict(kind="uncovered_letters", trial=trial["id"], tag=r["tag"], order=r["order"],
                                     top=r["top"], reason="neither letter among the top log probabilities: P = 0.5"))
            elif thinking and r["seed"]:
                failures.append(dict(kind="resampled_thought", trial=trial["id"], tag=r["tag"], order=r["order"],
                                     seed=r["seed"]))
        failures += [dict(kind="uniform_group", trial=trial["id"], reason=note) for note in notes]
    tag, question, high, low, _ = plans[0][2][0]
    example = [f"## Item 1 ({tag}), {'low' if flip else 'high'} end as A\n\nSystem: {LETTER_ONLY}\n\n```\n"
               f"{readable(letter_request(prefix, shown_for(config, trials[0]), question, [low, high] if flip else [high, low]))}\n```\n"
               for flip in range(ORDERS)]
    example.append("## Every item of this trial\n\n" + "\n".join(f"- {t}: {q!r} (A/B: {h!r} / {lw!r})"
                                                               for t, q, h, lw, _ in plans[0][2]) + "\n")
    if thinking:
        example.append("\nThinking: step 1 sends these messages with thinking on; step 2 sends them with thinking off "
                       "plus the partial assistant turn `<think>\\n{reasoning}\\n</think>\\n\\n` and reads the next "
                       "token's letters.\n")
    return records, rows, failures, example
