"""Direct-querying baselines: the VLM answers the participants' questions from what participants saw, without BToM.

Two implementations, each described in its own README:
- yybbbb: a Python package that runs inside this repository's pipeline (its task loaders, the pictures and wording
  participants saw, its scoring): qwen3.8-flash in four settings and Qwen4-Max with written ratings. Started from
  scripts/flash_baseline.py and scripts/qwen4max_baseline.py.
- cocomao: standalone scripts and the rating CSVs they produced for qwen3.8-flash in four settings (B1-B4). Not a
  Python package; the scripts ran outside this repository.
"""
