# VLM-BToM

VLM-BToM lets a vision-language model (VLM) fill in the parts of a Bayesian Theory of Mind (BToM) model that are usually hand-coded, and combines them with exact Bayesian inference in code.
For each trial the VLM designs five complementary formats for the pictures and fills in each one three times.
For each task it proposes the mental-state variables, their priors and how each state maps onto the rating scale.
For each reading it writes the action likelihood of every state.
Code checks the readings, enumerates the states, applies Bayes' rule and returns expected ratings on the participants' scale.

Authors: Yibo Yu, Yuming Feng and Xiyi Mao, Johns Hopkins University.
The write-up is [the report](docs/report.pdf).

## Goal

The project asks whether a VLM can replace the hand-built parts of BToM while the inference stays Bayesian.
The report answers four research questions:

1. How well does VLM-BToM match human judgments, and does it improve with a more capable VLM?
2. How do format design, mixing formats and choice-relevant construals (`decision_formats`) shape the match?
3. How much error comes from reading the pictures, and how much from the cognitive components?
4. What causes the largest gaps from human judgments?

The benchmarks are five classic visual ToM tasks: Aboody Egg Hunt, Aboody Pirates, Wu 1, Wu 2 and Baker Food Trucks, with 158 trials and 560 human-rated items in six evaluation scopes.

## Results

Mean Pearson r with human item means over the six scopes, from the report:

| Model | Mean r |
| --- | --- |
| Human split-half reliability, Spearman–Brown corrected | 0.97 |
| VLM-BToM, Qwen4 (`qwen4-max`) | 0.89 |
| VLM-BToM, Qwen3.8 (`qwen3.8-flash`) with `decision_formats` | 0.87 |
| Original hand-crafted BToM models | 0.86 |
| VLM-BToM, Qwen3.8 | 0.84 |
| Direct querying, Qwen4 | 0.81 |
| Direct querying, Qwen3.8 | 0.72 |

- Mixing the five formats keeps the match stable where single formats trade off against each other.
- On a 30-trial subset, hand-filled ground-truth readings raise the pooled r by only 0.018, so more accurate reading helps little.
- Turning thinking off lowers the mean r of VLM-BToM on Qwen3.8 from 0.83 to 0.52 in pipeline v1. Thinking on the likelihood step alone recovers most of that drop.
- The largest remaining errors come from readings that miss what a move made possible, and from overconfident priors.

The Qwen3.8 numbers come from pipeline v2 and the Qwen4 numbers from pipeline v1; [docs/proposal.md](docs/proposal.md) explains the two versions.

## Documents

- [Report](docs/report.pdf): the NeurIPS-format write-up of the project.
- [Proposal](docs/proposal.md): the problem, the model, the benchmarks, the two pipeline versions and the two implementations of direct querying.
- [Experiments](docs/experiments.md): the main results, thinking on and off, calibration, direct querying and compute.
- [Ablations](docs/ablations.md): formats, perception, the cognitive components, inference choices and thinking.
- [Code documentation](website/index.md): a bilingual MkDocs site, served with `uv sync --group docs` and `uv run --no-sync mkdocs serve`.

## Repository map

| Path | Contents |
| --- | --- |
| `src/vlmbtom/tasks/` | Task loaders for the five benchmarks and the Wu frame decoder |
| `src/vlmbtom/representation/format_choice/` | Components 0 to 2: format design (`proposer.py`), readings and their rule checks (`comparison.py`) |
| `src/vlmbtom/readouts/` | Components 4 to 8: states, priors and state scores (`mental_states.py`), the likelihood (`likelihood.py`), Bayes and the mixture over readings (`bayesian.py`), and direct forced choice |
| `src/vlmbtom/vlm/` | The VLM client: every request is asked at a named position of a named run, with a SQLite reply cache |
| `src/vlmbtom/evaluation/` | Scoring against human ratings: r, MAE, split-half reliability and the trial bootstrap |
| `src/vlmbtom/ablations_0_3/`, `ablations_4_7/` | Ablations of components 0 to 3, such as reading weights, render and compare, `decision_formats` and hand-filled readings, and of components 4 to 7 |
| `src/vlmbtom/scene_reading/` | Fixed scene readers, a separate tool that the model does not use |
| `src/vlmbtom/commands/` | Command-line entry points, run as `python -m vlmbtom.commands.<name>` |
| `src/baselines/yybbbb/` | Direct querying inside the pipeline: Qwen3.8 in four settings and Qwen4 written ratings; the report uses it |
| `src/baselines/cocomao/` | A second direct-querying implementation for Qwen3.8 (B1 to B4): standalone scripts and rating CSVs |
| `scripts/` | Batch drivers and helpers, such as `run_main_model.sh`, `flash_baseline.py` and the `qwen4max*.py` scripts |
| `docs/` | The report and the three public documents |
| `website/` | MkDocs sources for the code documentation |
| `data/external/`, `outputs/`, `.cache/` | Source datasets, run outputs and the reply cache; local only and ignored by git |

## Running

1. Install Python 3.11 or later and uv, then run `uv sync`.
2. Copy `.env.example` to `.env` and set `VLM_BASE_URL`, `VLM_MODEL` and `VLM_API_KEY`. Check the connection with `uv run --no-sync python -m vlmbtom.commands.check_api`.
3. Download the source datasets into `data/external/` as [setup](website/setup.md) lists, then build the tasks with `build_aboody_tasks` and `build_baker_tasks`.
4. Run one task with `uv run --no-sync python -m vlmbtom.commands.run_task <task> --send-baseline-requests`, then the same with `infer_mental_states <task>`. Tasks are `aboody1`, `aboody2`, `wu1`, `wu2` and `baker1`. `scripts/run_main_model.sh` runs all five with thinking on.
5. Direct querying: `python3 scripts/flash_baseline.py` and `python3 scripts/qwen4max_baseline.py`, each with `show` to print the prompts without sending anything.
6. Ablations run on top of a saved run: `run_ablations_0_3`, `run_ablations_4_7`, `run_decision_formats` and `run_hand_filled_readings`. Some of them send new requests. [Running experiments](website/experiments.md) lists every option.

## Notes for agents

- Requests cost money. `show` modes and `--trials ID ...` pilots are cheap; ask before starting a full run.
- Every command that sends requests runs under a run name, `--run NAME`, saved as `run.json` with its outputs. Giving an earlier name resumes that run from the reply cache; a new name sends every request again. The service is not deterministic, so a new run is a new sample.
- Run outputs go to `outputs/`, which is not in the repository. Do not commit `.env*`, `outputs/`, `.cache/` or `data/external/`.
- Pipeline v1 is tag `v1` and pipeline v2 is the current code. When reporting a number, name its pipeline version and run, as the tables in `docs/` do.
- Follow the report's terms: VLM-BToM, direct querying, format, reading, scope, Qwen3.8 and Qwen4, and component 0 to component 8 for the stages.
- Numbers in `docs/` match the report. Change both together, or say where they differ.
- There is no tracked test suite; check a change with a `show` run or a pilot on a few trials.

## License

[MIT](LICENSE).
