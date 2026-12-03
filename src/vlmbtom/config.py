"""Settings, read from environment variables (and an optional .env file)."""
import os
from urllib.parse import urlsplit
from typing import NamedTuple
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
ROOT = (CHECKOUT / Path(os.environ.get("VLM_PROJECT_ROOT", ".")).expanduser()).resolve()
SOURCE_ROOT = ROOT / Path(os.environ.get("VLM_SOURCE_ROOT", "data/external")).expanduser()
OUTPUT_ROOT = ROOT / Path(os.environ.get("VLM_OUTPUT_ROOT", "outputs")).expanduser()
TASK_ROOT = OUTPUT_ROOT / "tasks"
BAKER_CAMPUS_SOURCE = SOURCE_ROOT / "BToM/BeliefDesireInference"
DEFAULT_TIMEOUT_S = 900
DEFAULT_CONCURRENCY = 8
DEFAULT_IMAGE_MIN_TOKENS = 1024
MIN_IMAGE_TOKENS = 64
MAX_IMAGE_TOKENS = 16384


def require_source(path, purpose):
    """Locate a required source file or directory for a conversion."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {purpose}: {path}")
    return path


def token_limit(name):
    value = os.environ.get(name)
    if not value:
        return None
    limit = int(value)
    if limit < 0:
        raise ValueError(f"{name} must be nonnegative")
    return limit


def _load_dotenv(path: Path) -> None:
    """Minimal KEY=VALUE loader; real environment variables take precedence."""
    supported = {"VLM_BASE_URL", "VLM_API_KEY", "VLM_MODEL", "VLM_CACHE", "VLM_THINKING",
                 "VLM_TIMEOUT_S", "VLM_CONCURRENCY", "VLM_IMAGE_MIN_TOKENS", "WU_REPO",
                 "FORMAT_CHOICE_PROMPT_TOKEN_LIMIT", "FORMAT_CHOICE_COMPLETION_TOKEN_LIMIT",
                 "FORMAT_CHOICE_USAGE_LOG"}
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in supported:
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def thinking_setting() -> bool:
    """Return the global thinking switch VLM_THINKING (environment or project .env): "0" or unset is off, "1" on.

    It sets enable_thinking on every request that does not set it itself, and gives the runs their own output folder.
    Raise ValueError for any other value.
    """
    _load_dotenv(ROOT / ".env")
    value = os.environ.get("VLM_THINKING", "").strip()
    if value not in ("", "0", "1"):
        raise ValueError("VLM_THINKING must be 0 or 1")
    return value == "1"


class Settings(NamedTuple):
    """Connection, cache, request sizing, the thinking switch and optional format-choice accounting settings."""
    base_url: str
    api_key: str
    model: str
    cache_path: Path
    timeout_s: float
    concurrency: int
    image_min_tokens: int
    prompt_token_limit: int | None = None
    completion_token_limit: int | None = None
    usage_log: Path | None = None
    thinking: bool = False

    def banner(self, folder):
        sampling = "thinking (temperature 1.0, top_p 0.95)" if self.thinking else "non-thinking (temperature 0.7, top_p 0.8)"
        return (f"model={self.model} thinking={'on' if self.thinking else 'off'} sampling={sampling} "
                f"host={urlsplit(self.base_url).hostname} output={folder}")


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} is required. See website/setup.md")
    return value


def load_settings() -> Settings:
    """Read connection and runtime settings from the environment and project .env."""
    _load_dotenv(ROOT / ".env")
    cache = Path(os.environ.get("VLM_CACHE", ".cache/vlm_replies.sqlite")).expanduser()
    if not cache.is_absolute():
        cache = ROOT / cache
    minimum = int(os.environ.get("VLM_IMAGE_MIN_TOKENS", DEFAULT_IMAGE_MIN_TOKENS))
    if not MIN_IMAGE_TOKENS <= minimum <= MAX_IMAGE_TOKENS:
        raise ValueError(f"VLM_IMAGE_MIN_TOKENS must be between {MIN_IMAGE_TOKENS} and {MAX_IMAGE_TOKENS}")
    ledger = os.environ.get("FORMAT_CHOICE_USAGE_LOG")
    return Settings(
        prompt_token_limit=token_limit("FORMAT_CHOICE_PROMPT_TOKEN_LIMIT"),
        completion_token_limit=token_limit("FORMAT_CHOICE_COMPLETION_TOKEN_LIMIT"),
        usage_log=ROOT / Path(ledger).expanduser() if ledger else None,
        base_url=_required("VLM_BASE_URL").rstrip("/"),
        api_key=os.environ.get("VLM_API_KEY", "").strip(),
        model=_required("VLM_MODEL"),
        concurrency=int(os.environ.get("VLM_CONCURRENCY", DEFAULT_CONCURRENCY)),
        image_min_tokens=minimum,
        cache_path=cache,
        timeout_s=float(os.environ.get("VLM_TIMEOUT_S", DEFAULT_TIMEOUT_S)),
        thinking=thinking_setting(),
    )
