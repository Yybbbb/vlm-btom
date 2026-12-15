"""Run the Qwen4-Max VLM-alone baseline (thinking "high", written scores); the implementation is
src/baselines/yybbbb/qwen4_max/written.py.

This script only connects: it imports scripts/qwen4max.py first (Qwen4-Max from .env.qwen4max, thinking on at
"high", requests sent logged to outputs/models/qwen4-max-thinking/usage.jsonl), then runs the command.

Usage (from the repository root):
    python3 scripts/qwen4max_baseline.py show [task ...]        # print each task's first prompt; sends nothing
    python3 scripts/qwen4max_baseline.py task TASK [--run NAME] [--trials ID ...]
                                       # one task (a subset writes under subsets/); --run NAME resumes that run
    python3 scripts/qwen4max_baseline.py run                   # every task in turn, retried, then report
    python3 scripts/qwen4max_baseline.py report                # compare with the main model
BASELINE_CONCURRENCY (default 4) is the number of requests in flight.
Results: outputs/models/qwen4-max-thinking/<task>/baseline_written/; report: .../comparison/baseline_written.md.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("VLM_CONCURRENCY", os.environ.get("BASELINE_CONCURRENCY", "4"))
sys.path.insert(0, str(REPO / "scripts"))
import qwen4max  # noqa: E402,F401  Qwen4-Max, thinking on at "high", usage logged to usage.jsonl; adds src to the path

from baselines.yybbbb.qwen4_max.written import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:], script=Path(__file__).resolve(), usage=__doc__)
