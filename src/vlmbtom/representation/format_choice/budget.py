"""Reserve input and output capacity for concurrent fresh completions."""
import json
from hashlib import sha256
from math import inf
from threading import Condition
from ...vlm.client import EXPLICIT_MAX_PIXELS_THRESHOLD, PIXELS_PER_TOKEN, VLMClient


REQUEST_OVERHEAD = 128
PART_OVERHEAD = 32
IMAGE_OVERHEAD = 128


class LimitedClient(VLMClient):
    """A client that stops sending once optional prompt or completion token limits would be exceeded."""

    def __post_init__(self):
        super().__post_init__()
        limits = (self.settings.prompt_token_limit, self.settings.completion_token_limit)
        self.ledger = None
        if all(limit is None for limit in limits):
            return
        self.remaining = [inf if limit is None else limit for limit in limits]
        scope = sha256(json.dumps([self.settings.base_url, self.model_id]).encode()).hexdigest()
        self.ledger = self.settings.usage_log or self.settings.cache_path.with_name(f"format_choice_usage_{scope}.jsonl")
        if self.ledger.exists():
            for line in self.ledger.read_text().splitlines():
                usage = json.loads(line)["usage"]
                self.remaining[0] -= usage["prompt_tokens"]
                self.remaining[1] -= usage["completion_tokens"]
        self.budget_lock = Condition()
        self.in_flight = 0

    def _request(self, path, body):
        if self.ledger is None:
            return super()._request(path, body)
        # UTF-8 bytes bound text tokens conservatively. Vision requests use
        # the pixel threshold or the configured minimum, whichever is larger.
        prompt = REQUEST_OVERHEAD
        for message in body["messages"]:
            parts = message["content"]
            if isinstance(parts, str):
                prompt += len(parts.encode()) + PART_OVERHEAD
                continue
            for part in parts:
                prompt += PART_OVERHEAD
                if part["type"] == "text":
                    prompt += len(part["text"].encode())
                else:
                    prompt += max(EXPLICIT_MAX_PIXELS_THRESHOLD // PIXELS_PER_TOKEN, self.settings.image_min_tokens) + IMAGE_OVERHEAD
        # max_tokens bounds the reply after thinking; a thinking request can also spend its thinking budget.
        output = body["max_tokens"] + body.get("thinking_budget", 0)
        with self.budget_lock:
            while prompt > self.remaining[0] or output > self.remaining[1]:
                if not self.in_flight:
                    raise RuntimeError("Insufficient remaining token budget for another request")
                self.budget_lock.wait()
            self.in_flight += 1
            self.remaining[0] -= prompt
            self.remaining[1] -= output
        used_input = used_output = 0
        try:
            reply = super()._request(path, body)
            usage = reply["usage"]
            used_input, used_output = usage["prompt_tokens"], usage["completion_tokens"]
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.budget_lock, self.ledger.open("a") as stream:
                print(json.dumps(dict(usage=usage)), file=stream)
            return reply
        finally:
            with self.budget_lock:
                self.remaining[0] += prompt - used_input
                self.remaining[1] += output - used_output
                self.in_flight -= 1
                self.budget_lock.notify_all()
