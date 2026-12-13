"""Run a vlmbtom command with Qwen4-Max, thinking on, without changing the package.

Usage (from the repository root):
    python3 scripts/qwen4max.py check_api
    python3 scripts/qwen4max.py run_task wu1 --skip-baseline
    python3 scripts/qwen4max.py infer_mental_states wu1 --ablations fitted_gamma no_behaviour_as_prior

What it changes, for this process only:
- Connection: VLM_API_KEY and VLM_BASE_URL come from .env.qwen4max, never from .env or the shell, so Qwen4-Max is
  never billed to the flash key. VLM_CONCURRENCY, VLM_CACHE and VLM_TIMEOUT_S come from the shell, else that file.
- VLM_MODEL is qwen4-max and VLM_THINKING is 1, so results go to outputs/models/qwen4-max-thinking/.
- Replies are cached in .cache/vlm_replies_qwen4max.sqlite (VLM_CACHE in .env.qwen4max overrides).
- Thinking. Every request that thinks is sent with reasoning_effort "high" (the middle of Qwen4-Max's three levels)
  and no thinking_budget (the service refuses both together). Qwen4-Max counts thinking inside max_tokens (checked
  2026-12-04: max_tokens 64 stopped a reply after 64 thinking tokens), while on qwen3.8 max_tokens bounds only the
  reply after thinking. So max_tokens is sent raised by THINKING_ROOM: thinking is in effect unbounded, and the reply
  keeps the room it had in the qwen3.8 runs.
- Usage: each process appends the requests it sent (not cache hits), their tokens and seconds to
  outputs/models/qwen4-max-thinking/usage.jsonl when it exits.
- The reply cache key is the request as the package builds it, before these changes. So EFFORT and THINKING_ROOM must
  not change for a cache file and output folder already in use: give a new setting its own cache and folder.
"""
import atexit
import json
import os
import runpy
import sys
import threading
import time
from pathlib import Path

MODEL = "qwen4-max"
EFFORT = "high"
THINKING_ROOM = 131072
REPO = Path(__file__).resolve().parents[1]
ENV_FILE = REPO / ".env.qwen4max"
SETTINGS = ("VLM_API_KEY", "VLM_BASE_URL", "VLM_CONCURRENCY", "VLM_CACHE", "VLM_TIMEOUT_S")


def read_env_file(path):
    """Return the KEY=VALUE settings of path that this script uses; comments and blank lines are skipped."""
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if key.strip() in SETTINGS and value.strip():
                values[key.strip()] = value.strip().strip("'\"")
    return values


def configure():
    """Set this process's environment for Qwen4-Max. Raise SystemExit when .env.qwen4max is missing or mismatched."""
    if not ENV_FILE.exists():
        raise SystemExit(f"Missing {ENV_FILE}: copy the template and fill in VLM_API_KEY")
    values = read_env_file(ENV_FILE)
    key, url = values.get("VLM_API_KEY", ""), values.get("VLM_BASE_URL", "")
    if not key or not url:
        raise SystemExit(f"Fill in VLM_API_KEY and VLM_BASE_URL in {ENV_FILE}")
    os.environ.update(VLM_API_KEY=key, VLM_BASE_URL=url)
    for name, value in values.items():  # the shell may still set concurrency, cache and timeout
        os.environ.setdefault(name, value)
    os.environ["VLM_MODEL"] = MODEL
    os.environ["VLM_THINKING"] = "1"
    os.environ.setdefault("VLM_CACHE", ".cache/vlm_replies_qwen4max.sqlite")


configure()
sys.path.insert(0, str(REPO / "src"))

from vlmbtom.config import OUTPUT_ROOT  # noqa: E402
from vlmbtom.vlm.client import VLMClient  # noqa: E402

# Requests sent to the service by this process (cache hits are not sent), appended to USAGE_LOG on exit.
USAGE_LOG = OUTPUT_ROOT / "models" / f"{MODEL}-thinking" / "usage.jsonl"
USAGE_FIELDS = ("prompt_tokens", "cached_tokens", "image_tokens", "completion_tokens", "reasoning_tokens")
_usage = dict(requests=0, seconds=0.0, **{name: 0 for name in USAGE_FIELDS})
_usage_lock = threading.Lock()
_started = time.time()
_send = VLMClient._request


def _request(self, path, body, **kwargs):
    """Send body with Qwen4-Max's thinking settings when the request thinks; otherwise unchanged."""
    if body.get("enable_thinking"):
        body = {name: value for name, value in body.items() if name != "thinking_budget"}
        body["reasoning_effort"] = EFFORT
        if "max_tokens" in body:
            body["max_tokens"] += THINKING_ROOM
    start = time.monotonic()
    out = _send(self, path, body, **kwargs)
    usage = out.get("usage") or {}
    counts = dict(prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0),
                  cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                  image_tokens=(usage.get("prompt_tokens_details") or {}).get("image_tokens", 0),
                  reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
    with _usage_lock:
        _usage["requests"] += 1
        _usage["seconds"] += time.monotonic() - start
        for name, value in counts.items():
            _usage[name] += value or 0
    return out


def _write_usage():
    if _usage["requests"]:
        USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with USAGE_LOG.open("a") as log:
            log.write(json.dumps(dict(argv=sys.argv, started=_started, ended=time.time(), **_usage)) + "\n")


VLMClient._request = _request
atexit.register(_write_usage)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    module = f"vlmbtom.commands.{sys.argv[1]}"
    sys.argv = [module] + sys.argv[2:]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
