# VLM-BToM

The model proposes formats, reads each trial’s pictures in those formats and combines the readings by Bayesian inference. The VLM alone, answering from the pictures, is the baseline. The Baker builder also reconstructs the food hall, outside the five experiments.

## Quick start

Install uv and run these commands from the project directory. Configure `VLM_BASE_URL` and `VLM_MODEL` in the environment or the project-root `.env`. Endpoints using bearer authentication also need `VLM_API_KEY`. [Setup and settings](website/setup.md)

```sh
uv sync
uv run --no-sync python -m vlmbtom.commands.check_api
```

To prepare a dataset, run the model and score its predictions, follow [Running experiments](website/experiments.md).
The reply cache is local and only resumes a crashed run; replies stored before runs were named (`--run`) answer nothing.

## Documentation

Serve the English and Chinese documentation locally.

```sh
uv sync --group docs
uv run --no-sync mkdocs serve
```
