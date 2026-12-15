"""Run the qwen3.8-flash VLM-alone baseline in four settings ({written scores, 0/1 letter probabilities} x {thinking
off, on}); the implementation is src/baselines/yybbbb/qwen3_8_flash/.

This script only connects, before the package is imported:
- the key and endpoint come from the project's .env (VLM_API_KEY: a Bailian pay-as-you-go key, the one the flash main
  model uses);
- model qwen3.8-flash, thinking set per setting, images at VLM_IMAGE_MIN_TOKENS 1024;
- replies are cached in .cache/flash_baseline.sqlite (the connection check in .cache/flash_baseline_check.sqlite). As
  everywhere in the package, the cache answers only a resumed run: `task` runs as --run NAME (default a new name), and
  `pilot` and `run` retry a failed step under the step's run name, so a retry sends only what the failed try did not
  finish;
- FLASH_CONCURRENCY (default 16) requests in flight.

Usage (from the repository root):
    python3 scripts/flash_baseline.py show [task ...]        # print the prompts and request counts; sends nothing
    python3 scripts/flash_baseline.py check                  # a few tiny live requests (< 0.01 yuan)
    python3 scripts/flash_baseline.py pilot                  # 2 trials of every task in every setting, then the estimate
    python3 scripts/flash_baseline.py task CELL TASK [--run NAME] [--trials ID ...]
    python3 scripts/flash_baseline.py run [CELL ...]         # every task of the settings (default all four), retried;
                                                             # then the report
    python3 scripts/flash_baseline.py report                 # compare the settings with the flash main models
CELL is written_nothink, written_think, logits_nothink or logits_think; TASK is aboody1, aboody2, wu1, wu2 or baker1.
Results: outputs/baselines/qwen3.8-flash/<cell>/<task>/, the report outputs/baselines/qwen3.8-flash/report.md, the
usage ledger .../usage.jsonl, logs outputs/logs/flash_baseline/.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_FILE = REPO / ".env"
CACHE = REPO / ".cache" / "flash_baseline.sqlite"
CHECK_CACHE = REPO / ".cache" / "flash_baseline_check.sqlite"
ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL = "qwen3.8-flash"
SENDS = ("check", "pilot", "task", "run")


def read_env(path):
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def configure(sends):
    """Point the package at qwen3.8-flash on the pay-as-you-go endpoint with the project's key, this baseline's cache
    and concurrency. Runs before the package is imported."""
    values = read_env(ENV_FILE)
    base = (values.get("VLM_BASE_URL") or ENDPOINT).rstrip("/")
    key = values.get("VLM_API_KEY", "")
    if sends and not key:
        raise SystemExit(f"Fill in VLM_API_KEY (a Bailian pay-as-you-go key) in {ENV_FILE}; see .env.example")
    concurrency = os.environ.get("FLASH_CONCURRENCY") or "16"  # bench sets FLASH_CONCURRENCY for its steps
    os.environ.update(VLM_BASE_URL=base, VLM_MODEL=MODEL, VLM_API_KEY=key, VLM_THINKING="0", VLM_CACHE=str(CACHE),
                      VLM_CONCURRENCY=concurrency, VLM_IMAGE_MIN_TOKENS="1024",
                      VLM_TIMEOUT_S=values.get("VLM_TIMEOUT_S", "900"))


configure(len(sys.argv) > 1 and sys.argv[1] in SENDS)
sys.path.insert(0, str(REPO / "src"))

from baselines.yybbbb.qwen3_8_flash.runs import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:], script=Path(__file__).resolve(), check_cache=CHECK_CACHE, usage=__doc__)
