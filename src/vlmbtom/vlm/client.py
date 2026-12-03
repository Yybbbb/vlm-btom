"""Cached access to VLM chat completions."""
import base64
import http.client
from io import BytesIO
import json
import ssl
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
from functools import lru_cache
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageSequence

from .cache import ResponseCache, request_key
from ..config import ROOT, Settings, load_settings

# Scoring distributions depend on this wording across conditions.
LETTER_ONLY = "Reply with only the letter of your answer and nothing else."


# Retry a rate-limited request six times with 1, 2, 4, 8, 16 and 32 seconds of backoff (63 s in all): Bailian's
# per-account limits usually recover within a minute.
RATE_LIMIT_RETRIES = 6
# A timed-out, service-aborted or dropped request is sent again unchanged this many times in all.
TRANSPORT_ATTEMPTS = 3
# A connection that broke mid-request (a TLS record error, a reset, a truncated reply) is sent again, as a timeout is;
# a certificate failure or a refused connection is not transient and stops the run.
DROPPED_CONNECTION = (ssl.SSLError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError,
                      http.client.HTTPException)
DROPPED_RETRY_DELAY_S = 1
# A server-side failure (e.g. HTTP 500 "Inference engine abort") is sent again like a timeout, after a short pause.
SERVER_ERRORS = (500, 502, 503, 504)
SERVER_ERROR_DELAY_S = 2
# The service's HTTP 400 detail when it aborts generating a JSON reply.
JSON_GENERATION_REJECTION = "Model output became abnormal while generating a JSON response"
TRANSPORT_FAILURE_PREFIX = "transport-failure/"
# Convert the configured image token minimum into a pixel bound.
PIXELS_PER_TOKEN = 32**2
TOP_LOGPROBS = 5
# The owner's sampling settings, sent with every request under these field names; no call changes them. They follow
# the global switch VLM_THINKING, not each request's own thinking: with the switch off every request uses
# SAMPLING_PARAMETERS (Qwen's non-thinking recommendation, 2026-12-01), with it on every request uses
# THINKING_SAMPLING_PARAMETERS (Qwen3.8's thinking recommendation, 2026-12-03). So a request that always thinks in a
# switch-off run (an ablation) keeps the switch-off settings.
SAMPLING_PARAMETERS = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0, presence_penalty=1.5, repetition_penalty=1.0)
THINKING_SAMPLING_PARAMETERS = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=0.0,
                                    repetition_penalty=1.0)
DEFAULT_SEED = 0


def sampling_parameters(thinking_switch):
    """Return the sampling parameters of a run with the global thinking switch on (True) or off."""
    return THINKING_SAMPLING_PARAMETERS if thinking_switch else SAMPLING_PARAMETERS

# Thinking follows the global switch VLM_THINKING (Settings.thinking) on every request that does not set
# enable_thinking itself. With thinking on, a request's thinking_budget (or DEFAULT_THINKING_BUDGET) is sent; with
# thinking off no budget is sent, so the body is the same as a request that never named one.
DEFAULT_THINKING = False
# The budget of every main-model request with the switch on (components 0, 1, 4, 5, the state scores and 6); loose
# for the thinking pilot (2026-12-03), to be set from the measured use.
DEFAULT_THINKING_BUDGET = 16000
JSON_OUTPUT_TOKENS = 1024
MIN_OPTIONS = 2
MAX_OPTIONS = 20
OPTION_OUTPUT_TOKENS = 1
# Option questions are asked in this many cyclic orders of their options, averaged, to reduce order bias.
OPTION_ROTATIONS = 2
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


class Picture(NamedTuple):
    """A picture placed in a prompt after its label. An animated GIF is sent as all its frames."""

    path: str | Path
    label: str


def _frame_part(frame) -> dict:
    stream = BytesIO()
    frame.convert("RGB").save(stream, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()}}


def picture_parts(picture: Picture) -> list[dict]:
    """Return the label and image of picture; an animated GIF gives every frame in order, each labelled."""
    return list(_encoded_picture(picture))


@lru_cache(maxsize=None)
def _encoded_picture(picture: Picture) -> tuple:
    # The same instruction pictures go with many requests; encode each once. Callers copy before changing parts.
    return tuple(_picture_parts(picture))


def _picture_parts(picture: Picture) -> list[dict]:
    path = ROOT / picture.path
    if path.suffix.lower() != ".gif":
        return [text_part(picture.label + ":"), image_part(picture.path)]
    with Image.open(path) as image:
        count = getattr(image, "n_frames", 1)
        if count == 1:
            return [text_part(picture.label + ":"), image_part(picture.path)]
        parts = []
        for index, frame in enumerate(ImageSequence.Iterator(image)):
            parts += [text_part(f"{picture.label}, animation frame {index + 1} of {count}:"), _frame_part(frame)]
        return parts


def join(*pieces) -> list:
    """Return one prompt from text, Picture and prompt-list pieces, in order, merging adjacent text."""
    result = []
    for piece in pieces:
        for item in piece if isinstance(piece, list) else [piece]:
            if not isinstance(item, (str, Picture)):
                raise TypeError(f"prompt pieces are text or Picture, received {type(item).__name__}")
            if isinstance(item, str) and result and isinstance(result[-1], str):
                result[-1] += item
            elif item != "":
                result.append(item)
    return result


def message_content(prompt, image=None) -> list[dict]:
    """Message content for prompt, a text or a list of text and Picture pieces.

    With text, `image` is None, one path, or a list of paths sent first as labelled
    frames ("Frame 0:", "Frame 1:", ...), then the text. A list prompt places its
    pictures itself and takes no `image`.
    """
    if isinstance(prompt, list):
        if image is not None:
            raise ValueError("a prompt with pictures in place takes no separate images")
        return [part for piece in prompt
                for part in (picture_parts(piece) if isinstance(piece, Picture) else [text_part(piece)])]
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


class TransportFailure(RuntimeError):
    """A request timed out or the service aborted it on every attempt; the cache records it for replays."""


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

        Send the same body again after a timeout, a service abort of JSON generation or a dropped
        connection (DROPPED_CONNECTION), up to TRANSPORT_ATTEMPTS in all, then raise TransportFailure.
        Raise RuntimeError for other HTTP rejections (rate limits after their retries), ConnectionError
        for network failure (unreachable, refused, certificate) and ValueError for malformed JSON.
        """
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        req = urllib.request.Request(
            self.settings.base_url + path,
            data=json.dumps(body).encode(),
            headers=headers,
        )
        limited = 0
        failures = []
        while len(failures) < TRANSPORT_ATTEMPTS:
            try:
                with urllib.request.urlopen(req, timeout=self.settings.timeout_s) as reply:
                    return json.load(reply)
            except urllib.error.HTTPError as error:
                with error:
                    detail = error.read().decode("utf-8", errors="replace")
                if self.settings.api_key:
                    detail = detail.replace(self.settings.api_key, "[redacted]")
                if error.code == 400 and JSON_GENERATION_REJECTION in detail:
                    failures.append("service aborted JSON generation")
                    continue
                if error.code in SERVER_ERRORS:
                    failures.append(f"server error HTTP {error.code}")
                    time.sleep(SERVER_ERROR_DELAY_S)
                    continue
                if error.code != 429 or limited == retries:
                    raise RuntimeError(f"VLM server returned HTTP {error.code}: {detail}") from None
                with self._lock:
                    self.stats.rate_limit_retries += 1
                time.sleep(2**limited)
                limited += 1
            except (TimeoutError, urllib.error.URLError, *DROPPED_CONNECTION) as error:
                if isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError):
                    failures.append(f"timed out after {self.settings.timeout_s:g} seconds (VLM_TIMEOUT_S)")
                    continue
                cause = error.reason if isinstance(error, urllib.error.URLError) else error
                if isinstance(cause, DROPPED_CONNECTION) and not isinstance(cause, ssl.SSLCertVerificationError):
                    failures.append(f"connection dropped ({type(cause).__name__})")
                    time.sleep(DROPPED_RETRY_DELAY_S)
                    continue
                raise ConnectionError("VLM server not reachable") from None
        raise TransportFailure(f"request failed {TRANSPORT_ATTEMPTS} times: " + "; ".join(failures))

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

        Raises ConnectionError for an unreachable server, TransportFailure when every attempt
        timed out or was aborted by the service, RuntimeError for HTTP rejection or cache-only
        miss, ValueError for invalid JSON, TypeError for unserializable parameters and
        sqlite3.Error on cache failure.

        Every request carries the run's sampling parameters (sampling_parameters(); SAMPLING_PARAMETERS or, with the
        global switch on, THINKING_SAMPLING_PARAMETERS); params that set one of them raise ValueError.
        enable_thinking defaults to the global switch (Settings.thinking); thinking_budget is sent only
        when thinking is on (default DEFAULT_THINKING_BUDGET).
        For repeated samples pass a distinct seed per sample: the seed is part of the cache key,
        so each sample is cached separately.
        """
        sampling = sampling_parameters(self.settings.thinking)
        fixed = sorted(sampling.keys() & params.keys())
        if fixed:
            raise ValueError(f"sampling parameters are the same for every request: {', '.join(fixed)}")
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
        params = dict(params)
        thinking = params.pop("enable_thinking", self.settings.thinking)
        budget = params.pop("thinking_budget", DEFAULT_THINKING_BUDGET)
        body = dict(model=self.model_id, messages=sized, **sampling, seed=DEFAULT_SEED, enable_thinking=thinking)
        if thinking:
            body["thinking_budget"] = budget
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
                    with self._lock:
                        failure = self._cache.get(TRANSPORT_FAILURE_PREFIX + key)
                    if failure is not None:
                        raise TransportFailure(failure["reason"])
                    raise MissingCachedRequest(f"Missing cached request {key}")
                with self._slots:
                    start = time.monotonic()
                    try:
                        out = self._request("/chat/completions", body)
                    except TransportFailure as error:
                        with self._lock:
                            self._cache.put(TRANSPORT_FAILURE_PREFIX + key, self.model_id, dict(reason=str(error)))
                        raise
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
            [{"role": "user", "content": message_content(prompt, image)}], **params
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
        self, question, options: list[str], image=None, *, rotations: int, bound_missing: bool = False
    ) -> OptionScores:
        """Score question (text, or text and Picture pieces) against options, with optional image path(s) and rotations cyclic orders.

        For each order, use the best first-token log probability for each stripped
        letter. Divide residual mass equally among missing letters, capping each
        at the smallest returned probability; with bound_missing, each missing letter takes the smallest
        returned probability (the fifth best), its upper bound. Normalize
        within each order, realign to the original options and average equally.
        Return OptionScores with those probabilities, mean pre-normalization mass
        (including substitutions), and missing option names in presentation order
        for each rotation. covered means every letter appeared in every order.

        Raises ValueError for option counts outside 2–20, OptionScoringError for absent
        alternatives or zero option mass, and the transport, cache and image errors documented
        in chat and image_part.

        Thinking is always off here, whatever the global switch: the letters are read from the first output
        token, which with thinking on would be the start of the thinking, not the answer.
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
            ending = f"\n{listing}\nAnswer with a single letter."
            prompt = join(question, ending) if isinstance(question, list) else question + ending
            out = self.chat(
                [
                    {"role": "system", "content": LETTER_ONLY},
                    {"role": "user", "content": message_content(prompt, image)},
                ],
                max_tokens=OPTION_OUTPUT_TOKENS,
                enable_thinking=False,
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
            if bound_missing:
                share = min(returned)
            else:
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
