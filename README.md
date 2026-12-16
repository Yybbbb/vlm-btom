# VLM-BToM

The model proposes formats, reads each trial’s pictures in those formats and combines the readings by Bayesian inference. The VLM alone, answering from the pictures, is the baseline. The Baker builder also reconstructs the food hall, outside the five experiments.

## Documents

- [Report](docs/report.pdf): the NeurIPS-format write-up of the project.
- [Proposal](docs/proposal.md): the problem, the model, the benchmarks, the two pipeline versions and the two implementations of direct querying.
- [Experiments](docs/experiments.md): the main results, thinking on and off, calibration, direct querying and compute.
- [Ablations](docs/ablations.md): formats, perception, the cognitive components, inference choices and thinking.

## Quick start

Install uv and run these commands from the project directory. Configure `VLM_BASE_URL` and `VLM_MODEL` in the environment or the project-root `.env`. Endpoints using bearer authentication also need `VLM_API_KEY`. [Setup and settings](website/setup.md)

```sh
uv sync
uv run --no-sync python -m vlmbtom.commands.check_api
```

To prepare a dataset, run the model and score its predictions, follow [Running experiments](website/experiments.md).
The reply cache is local and only resumes a crashed run.

## Documentation

Serve the English and Chinese documentation locally.

```sh
uv sync --group docs
uv run --no-sync mkdocs serve
```
