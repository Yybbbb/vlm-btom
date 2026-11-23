"""Cached access to VLM chat completions."""
import base64
import json
import math
from concurrent.futures import ThreadPoolExecutor
from weakref import WeakValueDictionary
from threading import Lock, BoundedSemaphore, local
import string
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from pathlib import Path

from .cache import ResponseCache, request_key
from ..config import ROOT, Settings, load_settings

# Scoring distributions depend on this wording across conditions.
LETTER_ONLY = "Reply with only the letter of your answer and nothing else."


# Allow three retries with one, two and four seconds of backoff.
RATE_LIMIT_RETRIES = 3
# Convert the configured image token minimum into a pixel bound.
PIXELS_PER_TOKEN = 32**2
TOP_LOGPROBS = 5
SAMPLING_TEMPERATURE = 0.7
DEFAULT_TEMPERATURE = 0
DEFAULT_SEED = 0
DEFAULT_THINKING = False
JSON_OUTPUT_TOKENS = 1024
MIN_OPTIONS = 2
MAX_OPTIONS = 20
OPTION_OUTPUT_TOKENS = 1
# Send an explicit upper bound when the requested minimum exceeds this value.
EXPLICIT_MAX_PIXELS_THRESHOLD = 2621440


_missing_option_calls = ContextVar("missing_option_calls", default=None)


@contextmanager
def collect_missing_options():
    """Collect uncovered scoring calls, including calls made through a reader wrapper.

    Takes no arguments. Yield a list in call order, with one list of missing option
    names per rotation of each uncovered call. Propagates errors from the caller.
    """
    calls = []
    token = _missing_option_calls.set(calls)
    try:
        yield calls
    finally:
        _missing_option_calls.reset(token)


def text_part(text: str) -> dict:
    """Return a message content item containing the supplied text. No errors for string input."""
    return {"type": "text", "text": text}


def image_part(path: str | Path) -> dict:
    """Encode image path as a base64 message item. Raises KeyError for unknown suffixes and OSError on read failure."""
    path = ROOT / path
    mime = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "gif": "image/gif",
        "webp": "image/webp",
    }[path.suffix.lower().lstrip(".")]
    b64 = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _content(prompt: str, image) -> list[dict]:
    """Message content: the image(s) first, then the text.

    `image` is None, one path, or a list of paths. A list is sent as labelled
    frames ("Frame 0:", "Frame 1:", ...). Images come before the text so that
    calls sharing the same images share a prefix the server can reuse.
    """
    if image is None:
        return [text_part(prompt)]
    if isinstance(image, (str, Path)):
        return [image_part(image), text_part(prompt)]
    parts = []
    for i, path in enumerate(image):
        parts += [text_part(f"Frame {i}:"), image_part(path)]
    return parts + [text_part(prompt)]


def ordered_map(client, function, items):
    """Apply function to items using client's available workers. Return results in input order.

    Cache-only clients and stand-ins run serially. Exceptions from function propagate.
    Nested calls share the same worker allowance.
    """
    if not isinstance(client, VLMClient) or client.cache_only:
        return list(map(function, items))
    items = list(items)
    collected = _missing_option_calls.get()
    missing = [[] for _ in items]
    results = [None] * len(items)
    pending = iter(enumerate(items))
    lock = Lock()

    def consume():
        """Fill result slots from pending work. Propagate worker errors."""
        while True:
            with lock:
                job = next(pending, None)
            if job is None:
                return
            index, item = job
            if collected is None:
                results[index] = function(item)
            else:
                with collect_missing_options() as calls:
                    results[index] = function(item)
                    missing[index] = calls

    workers = 0
    try:
        while workers < len(items) - 1 and client._workers.acquire(blocking=False):
            workers += 1
        if workers:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(copy_context().run, consume) for _ in range(workers)]
                consume()
                for future in futures:
                    future.result()
        else:
            consume()
    finally:
        for _ in range(workers):
            client._workers.release()
    if collected is not None:
        for calls in missing:
            collected.extend(calls)
    return results


def option_orders(items, rotations):
    """Return the cyclic presentations in scoring order."""
    count = max(1, min(rotations, len(items)))
    return [items[offset:] + items[:offset] for offset in range(count)]


class MissingCachedRequest(RuntimeError):
    """A cache-only lookup has no response for the request body."""


class OptionScoringError(RuntimeError):
    """The server returned insufficient probability information to score the options."""


@dataclass
class OptionScores:
    """Store aligned probs, average option mass, covered status and missing_options per order."""

    probs: list[float]  # normalized over the options, in the order given
    mass: float  # raw probability mass that fell on the option labels
    covered: bool
    missing_options: list[list[str]]


@dataclass
class Stats:
    """Construct usage totals from calls attempted, cache_hits, elapsed time for successful HTTP requests including retries, prompt_tokens and completion_tokens consumed.
    All counters default to zero. Construction performs no I/O or validation.
    """
    live_tokens: dict[str, int] = field(default_factory=dict)
    image_tokens: int = 0
    reasoning_tokens: int = 0
    rate_limit_retries: int = 0
    calls: int = 0
    cache_hits: int = 0
    seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    def __str__(self) -> str:
        return (
            f"{self.calls} calls ({self.cache_hits} cached), "
            f"{self.seconds:.1f}s elapsed HTTP request time, "
            f"{self.prompt_tokens} prompt + {self.completion_tokens} completion tokens, "
            f"including {self.cached_tokens} service-cached input tokens, {self.image_tokens} image and {self.reasoning_tokens} reasoning tokens, "
            f"{self.rate_limit_retries} rate-limit retries, live token usage {self.live_tokens}"
        )


@dataclass
class VLMClient:
    """Construct a chat client using settings and accumulating usage in stats.

    cache_only opens the cache read-only and rejects completion misses.
    Defaults load settings and start fresh counters. Construction propagates
    configuration errors, directory OSError and SQLite database errors.
    """
    settings: Settings = field(default_factory=load_settings)
    stats: Stats = field(default_factory=Stats)
    cache_only: bool = False

    def __post_init__(self):
        if self.settings.concurrency < 1:
            raise ValueError("VLM_CONCURRENCY must be positive")
        self._cache = ResponseCache(self.settings.cache_path, readonly=self.cache_only)
        self._lock = Lock()
        self._last = local()
        self._pending = WeakValueDictionary()
        self._workers = BoundedSemaphore(max(0, self.settings.concurrency - 1))
        self._slots = BoundedSemaphore(self.settings.concurrency)

    # ---- transport ----------------------------------------------------------
    def _request(self, path: str, body: dict, *, retries=RATE_LIMIT_RETRIES) -> dict:
        """POST body to path and return a decoded completion with choices and usage.

        Raise RuntimeError for HTTP rejection, ConnectionError for network failure,
        TimeoutError on timeout and ValueError for malformed JSON.
        """
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        req = urllib.request.Request(
            self.settings.base_url + path,
            data=json.dumps(body).encode(),
            headers=headers,
        )
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.settings.timeout_s) as reply:
                    return json.load(reply)
            except urllib.error.HTTPError as error:
                with error:
                    detail = error.read().decode("utf-8", errors="replace")
                if error.code != 429 or attempt == retries:
                    if self.settings.api_key:
                        detail = detail.replace(self.settings.api_key, "[redacted]")
                    raise RuntimeError(f"VLM server returned HTTP {error.code}: {detail}") from None
                with self._lock:
                    self.stats.rate_limit_retries += 1
                time.sleep(2**attempt)
            except (TimeoutError, urllib.error.URLError) as error:
                if isinstance(error, TimeoutError) or isinstance(error.reason, TimeoutError):
                    raise TimeoutError(f"VLM request timed out after {self.settings.timeout_s:g} seconds (VLM_TIMEOUT_S)") from None
                raise ConnectionError("VLM server not reachable") from None

    @property
    def model_id(self) -> str:
        """Return the configured service model identifier."""
        return self.settings.model

    @property
    def last_request(self):
        """Return (cache hit, elapsed HTTP request seconds) for this thread. Raise AttributeError before its first reply."""
        return self._last.request

    # ---- core call ----------------------------------------------------------
    def chat(self, messages: list[dict], **params) -> dict:
        """Return the decoded completion for messages and request overrides params.

        Raises ConnectionError for an unreachable server, TimeoutError on timeout,
        RuntimeError for HTTP rejection or cache-only miss, ValueError for invalid
        JSON, TypeError for unserializable parameters and sqlite3.Error on cache failure.

        For sampled calls pass temperature > 0 and a distinct seed per sample:
        the seed is part of the cache key, so each sample is cached separately.
        """
        pixels = self.settings.image_min_tokens * PIXELS_PER_TOKEN
        size = {"min_pixels": pixels}
        if pixels > EXPLICIT_MAX_PIXELS_THRESHOLD:
            size["max_pixels"] = pixels
        sized = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = [dict(part, **size)
                           if part.get("type") == "image_url" else part for part in content]
            sized.append(dict(message, content=content))
        body = dict(model=self.model_id, messages=sized, temperature=DEFAULT_TEMPERATURE, seed=DEFAULT_SEED, enable_thinking=DEFAULT_THINKING)
        body.update(params)
        key = request_key(self.model_id, body)
        with self._lock:
            self.stats.calls += 1
            gate = self._pending.setdefault(key, Lock())
        with gate:
            with self._lock:
                out = self._cache.get(key)
                if out is not None:
                    self.stats.cache_hits += 1
            cached = out is not None
            elapsed = 0.0
            if not cached:
                if self.cache_only:
                    raise MissingCachedRequest(f"Missing cached request {key}")
                with self._slots:
                    start = time.monotonic()
                    out = self._request("/chat/completions", body)
                with self._lock:
                    elapsed = time.monotonic() - start
                    self.stats.seconds += elapsed
                    self._cache.put(key, self.model_id, out)
                    out = self._cache.get(key)
            self._last.request = cached, elapsed
            usage = out.get("usage", {})
            counts = dict(prompt_tokens=usage.get("prompt_tokens", 0),
                          completion_tokens=usage.get("completion_tokens", 0),
                          cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                          image_tokens=(usage.get("prompt_tokens_details") or {}).get("image_tokens", 0),
                          reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
            with self._lock:
                for name, value in counts.items():
                    setattr(self.stats, name, getattr(self.stats, name) + value)
                    if not cached:
                        self.stats.live_tokens[name] = self.stats.live_tokens.get(name, 0) + value
            return out

    # ---- conveniences -------------------------------------------------------
    def text(self, prompt: str, image=None, **params) -> str:
        """Return assistant text for prompt, optional image path(s) and chat params.

        Propagates chat and image_part errors and KeyError or IndexError for malformed replies.
        """
        out = self.chat(
            [{"role": "user", "content": _content(prompt, image)}], **params
        )
        return out["choices"][0]["message"]["content"]

    def json(self, prompt: str, image=None, **params) -> dict:
        """Return decoded JSON for prompt, optional image path(s) and chat params.

        Propagates text errors and raises ValueError for invalid JSON.
        """
        params.setdefault("max_tokens", JSON_OUTPUT_TOKENS)
        raw = self.text(
            prompt, image, response_format={"type": "json_object"}, **params
        )
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"model did not return valid JSON: {raw[:200]!r}") from e

    def score_options(
        self, question: str, options: list[str], image=None, *, rotations: int
    ) -> OptionScores:
        """Score question against options, with optional image path(s) and rotations cyclic orders.

        For each order, use the best first-token log probability for each stripped
        letter. Divide residual mass equally among missing letters, capping each
        at the smallest returned probability. Normalize
        within each order, realign to the original options and average equally.
        Return OptionScores with those probabilities, mean pre-normalization mass
        (including substitutions), and missing option names in presentation order
        for each rotation. covered means every letter appeared in every order.

        Raises ValueError for option counts outside 2–20, OptionScoringError for absent
        alternatives or zero option mass, and the transport, cache and image errors documented
        in chat and image_part.
        """
        count = len(options)
        if not MIN_OPTIONS <= count <= MAX_OPTIONS:
            raise ValueError(f"need between {MIN_OPTIONS} and {MAX_OPTIONS} options")
        labels = string.ascii_uppercase[:count]
        orders = option_orders(list(range(count)), rotations)
        probabilities = [0.0] * count
        masses = []
        missing_options = []

        def score_order(order):
            """Score one rotation. Return indices, raw weights, mass and missing names. Chat errors propagate."""
            listing = "\n".join(
                f"{label}. {options[index]}" for label, index in zip(labels, order)
            )
            prompt = f"{question}\n{listing}\nAnswer with a single letter."
            out = self.chat(
                [
                    {"role": "system", "content": LETTER_ONLY},
                    {"role": "user", "content": _content(prompt, image)},
                ],
                max_tokens=OPTION_OUTPUT_TOKENS,
                logprobs=True,
                top_logprobs=TOP_LOGPROBS,
            )
            entries = (out["choices"][0].get("logprobs") or {}).get("content") or []
            if not entries:
                raise OptionScoringError(
                    "server returned no logprobs; check the runtime supports them"
                )
            alternatives = entries[0].get("top_logprobs")
            if not alternatives:
                raise OptionScoringError("server returned no alternative token log probabilities")
            best_logprob = {}
            for alternative in alternatives:
                token = alternative["token"].strip()
                best_logprob[token] = max(best_logprob.get(token, -math.inf), alternative["logprob"])

            returned = [math.exp(item["logprob"]) for item in alternatives]
            names = [options[index] for label, index in zip(labels, order) if label not in best_logprob]
            missing = len(names)
            share = min(min(returned), max(0, 1 - math.fsum(returned)) / missing) if missing else 0
            weights = [math.exp(best_logprob[label]) if label in best_logprob else share for label in labels]
            mass = sum(weights)
            if mass == 0:
                raise OptionScoringError("No probability mass available for any option")
            return order, weights, mass, names

        for order, weights, mass, names in ordered_map(self, score_order, orders):
            missing_options.append(names)
            masses.append(mass)
            for index, weight in zip(order, weights):
                probabilities[index] += (weight / mass) / len(orders)

        covered = not any(missing_options)
        collected = _missing_option_calls.get()
        if not covered and collected is not None:
            collected.append(missing_options)
        return OptionScores(probabilities, sum(masses) / len(orders), covered, missing_options)
