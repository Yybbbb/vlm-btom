"""Check the configured endpoint for every kind of request the model sends, live (a throwaway reply cache, run
"check_api", each check at its own position).

Checks, each ok or FAILED (the exit status is 1 if any fails):
- text: a short text reply;
- pictures: one request with --pictures labelled pictures (coloured squares); the reply must name the colours;
  set --pictures to the largest number of pictures a request sends to check the service's limit;
- json: response_format json_object, and the reply parses;
- options: first-token letter probabilities in both orders, as the priors and the likelihood read them;
- thinking: with enable_thinking true the reply reports reasoning, with false it reports none.
Information only: whether temperature (0 against 0.7) changes the letter probabilities, and whether min_pixels changes
the image token count.
"""
import argparse
import copy
import json
import math
import tempfile
from pathlib import Path

from PIL import Image

from vlmbtom.config import load_settings
from vlmbtom.vlm.client import (LETTER_ONLY, SAMPLING_PARAMETERS, TOP_LOGPROBS, VLMClient, message_content,
                                text_part)

PROBE_OUTPUT_TOKENS = 8
COLOURS = {"red": (220, 30, 30), "green": (30, 160, 60), "blue": (30, 60, 220), "yellow": (240, 210, 30),
           "black": (10, 10, 10)}
OPTION_QUESTION = "What is two plus two?\nA. 4\nB. 5\nAnswer with a single letter."
THINKING_QUESTION = "What is 17 times 23? Reply with the number only."


def reasoning(reply):
    """Return the reasoning tokens a reply reports (usage or a reasoning_content field)."""
    details = (reply.get("usage") or {}).get("completion_tokens_details") or {}
    message = reply["choices"][0]["message"]
    return details.get("reasoning_tokens") or len(message.get("reasoning_content") or "")


def letter_probabilities(reply):
    """Return the probabilities of A and B among the first token's top log probabilities."""
    entries = reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    best = {}
    for entry in entries:
        token = entry["token"].strip()
        best[token] = max(best.get(token, -math.inf), entry["logprob"])
    return {letter: math.exp(best[letter]) if letter in best else None for letter in "AB"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pictures", type=int, default=2, help="Pictures in the picture check (default 2)")
    args = parser.parse_args()
    settings = load_settings()
    print(settings.banner("none"), flush=True)
    results = {}

    def check(name, function):
        try:
            ok, detail = function()
        except Exception as error:  # report every failure and go on with the other checks
            ok, detail = False, f"{type(error).__name__}: {' '.join(str(error).splitlines())[:300]}"
        results[name] = ok
        print(f"{'ok    ' if ok else 'FAILED'} {name}: {detail}", flush=True)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        client = VLMClient(settings._replace(cache_path=folder / "probe.sqlite"), run="check_api")
        live = VLMClient(settings._replace(cache_path=folder / "raw.sqlite"))

        def text():
            reply = client.text("What is two plus two?", position=dict(stage="check_api", check="text"),
                                enable_thinking=False, max_tokens=PROBE_OUTPUT_TOKENS)
            return bool(reply.strip()), repr(reply.strip()[:40])

        def pictures():
            names = [list(COLOURS)[i % len(COLOURS)] for i in range(args.pictures)]
            paths = []
            for i, name in enumerate(names):
                path = folder / f"square_{i}.png"
                Image.new("RGB", (64, 64), COLOURS[name]).save(path)
                paths.append(path)
            out = client.chat([{"role": "user", "content": message_content(
                f"Name the colour of each of the {len(paths)} frames, in order, one word each, separated by commas.",
                paths)}], position=dict(stage="check_api", check="pictures"), enable_thinking=False,
                max_tokens=16 * len(paths) + 32)
            reply = out["choices"][0]["message"]["content"].lower()
            said = [word.strip(" .") for word in reply.split(",")]
            right = sum(a == b for a, b in zip(said, names))
            tokens = (out.get("usage") or {}).get("prompt_tokens")
            return right == len(names), f"{right}/{len(names)} colours right, {tokens} prompt tokens"

        def json_reply():
            reply = client.json('Return the JSON object {"answer": n} where n is two plus two.',
                                position=dict(stage="check_api", check="json"), enable_thinking=False)
            return reply.get("answer") == 4, json.dumps(reply)

        def options():
            scores = client.score_options("What is two plus two?", ["4", "5"], rotations=2,
                                          position=dict(stage="check_api", check="options"))
            return (scores.covered and scores.probs[0] > 0.9,
                    f"P(4) = {scores.probs[0]:.4f} over both orders, letter mass {scores.mass:.4f}")

        def thinking():
            on = client.chat([{"role": "user", "content": THINKING_QUESTION}],
                             position=dict(stage="check_api", check="thinking", thinking=True), enable_thinking=True,
                             thinking_budget=1024, max_tokens=64)
            off = client.chat([{"role": "user", "content": THINKING_QUESTION}],
                              position=dict(stage="check_api", check="thinking", thinking=False),
                              enable_thinking=False, max_tokens=64)
            answers = [reply["choices"][0]["message"]["content"].strip() for reply in (on, off)]
            ok = reasoning(on) > 0 and reasoning(off) == 0 and all(answers)
            return ok, (f"on: {reasoning(on)} reasoning, answer {answers[0][:20]!r}; "
                        f"off: {reasoning(off)} reasoning, answer {answers[1][:20]!r}")

        for name, function in (("text", text), ("pictures", pictures), ("json", json_reply), ("options", options),
                               ("thinking", thinking)):
            check(name, function)

        # Information only: raw bodies built as VLMClient.chat builds them, sent without the cache.
        base = dict(model=settings.model, **SAMPLING_PARAMETERS, seed=0, enable_thinking=False)
        try:
            replies = {}
            for temperature in (0, SAMPLING_PARAMETERS["temperature"]):
                body = dict(base, temperature=temperature, max_tokens=1, logprobs=True, top_logprobs=TOP_LOGPROBS,
                            messages=[{"role": "system", "content": LETTER_ONLY},
                                      {"role": "user", "content": [text_part(OPTION_QUESTION)]}])
                replies[temperature] = letter_probabilities(live._request("/chat/completions", body))
            print(f"info   temperature: letter probabilities at 0 {replies[0]}, at 0.7 "
                  f"{replies[SAMPLING_PARAMETERS['temperature']]}", flush=True)
        except Exception as error:
            print(f"info   temperature: not measured ({type(error).__name__}: {str(error)[:200]})", flush=True)
        try:
            path = folder / "square_size.png"
            Image.new("RGB", (512, 512), COLOURS["red"]).save(path)
            counts = {}
            for tokens in (64, 1024):
                content = copy.deepcopy(message_content("What colour is this picture? One word.", path))
                content[0]["min_pixels"] = tokens * 1024
                body = dict(base, max_tokens=4, messages=[{"role": "user", "content": content}])
                counts[tokens] = (live._request("/chat/completions", body).get("usage") or {}).get("prompt_tokens")
            note = "min_pixels is applied" if counts[64] != counts[1024] else "min_pixels seems ignored"
            print(f"info   min_pixels: prompt tokens {counts[64]} at 64 image tokens, {counts[1024]} at 1024 ({note})",
                  flush=True)
        except Exception as error:
            print(f"info   min_pixels: not measured ({type(error).__name__}: {str(error)[:200]})", flush=True)
    failed = [name for name, ok in results.items() if not ok]
    print("all checks ok" if not failed else "FAILED: " + ", ".join(failed), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
