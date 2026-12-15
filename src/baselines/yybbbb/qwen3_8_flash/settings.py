"""The four settings, where their results go, and the price assumption for the usage ledger."""
from typing import NamedTuple

from vlmbtom.config import OUTPUT_ROOT


class Cell(NamedTuple):
    name: str
    written: bool
    thinking: bool
    label: str


CELLS = {cell.name: cell for cell in (
    Cell("written_nothink", True, False, "写分·不思考"),
    Cell("written_think", True, True, "写分·开思考"),
    Cell("logits_nothink", False, False, "logits·不思考"),
    Cell("logits_think", False, True, "logits·开思考"),
)}
RESULTS = OUTPUT_ROOT / "baselines" / "qwen3.8-flash"
USAGE = RESULTS / "usage.jsonl"  # one line per run of a setting on a task: its requests, tokens and time
LOGS = OUTPUT_ROOT / "logs" / "flash_baseline"
PILOT_TRIALS = 2
# yuan per million tokens, the assumption of《VLM-BToM 实验结果》section 3 (cached input billed at 20%)
PRICE = dict(input=0.8, cached=0.16, output=2.7)
MAIN_MODELS = (("main_think", "主模型·开思考", "qwen3.8-flash-thinking"), ("main_nothink", "主模型·不思考", "qwen3.8-flash"))


def cost(tokens):
    return ((tokens["prompt_tokens"] - tokens["cached_tokens"]) * PRICE["input"] + tokens["cached_tokens"] * PRICE["cached"]
            + tokens["completion_tokens"] * PRICE["output"]) / 1e6
