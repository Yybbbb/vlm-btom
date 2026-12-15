# Direct querying inside the pipeline

The VLM answers the participants' questions from what participants saw, without BToM. This package builds every request from this repository's task data, so the VLM sees the same instructions, pictures and question wording as the rest of the pipeline, and its ratings are scored by the same code as VLM-BToM. The direct-querying results in the report, for both backbones, come from this package.

Each request shows:

- the participant instructions with their pictures;
- every frame of the trial, and the picture participants saw next to the questions, with the package's caption;
- the trial's questions in the wording participants saw. A food-truck trial uses its own wording, which names the student. Wu uses the displayed question and slider labels, and Wu 2 names the players.

## qwen3.8-flash in four settings (`qwen3_8_flash/`)

| Setting | Thinking | How the rating is read | Asks per trial |
|---|---|---|---|
| `written_nothink` | off | One request asks every item; the model writes a whole number on each item's scale, in JSON. | 3, averaged |
| `written_think` | on | As above. | 3, averaged |
| `logits_nothink` | off | Each item becomes a two-option question between the ends of its scale. The probability of the high end comes from the answer letter's log probability and is mapped onto the scale. | 2 per item, one per letter order, averaged |
| `logits_think` | on | As above, read in two steps: a request with thinking on gives the model's reasoning, then the same request with thinking off continues after that reasoning for one token, where the letters are read. | 2 per item, each in two steps |

- The three written asks use seeds 0, 1 and 2, and rotate the options of a question group by one place each time. A reply that fails validation is asked again with the reason, up to 3 times per seed and over up to 6 seeds.
- Baker's belief possibilities are each asked as very likely or very unlikely, then normalized like the human ratings.
- Letters are read by the package's rule (`client.score_options`): each letter's best log probability among the top 5 of the first answer token.
- Thinking uses a budget of 16,000 and Qwen's thinking sampling parameters, as on the VLM-BToM main model.

## Qwen4-Max with written ratings (`qwen4_max/`)

Thinking at `reasoning_effort` "high" with no budget, the main model's setting for Qwen4-Max. Each trial is asked twice: once as participants saw it, once with every question group's options rotated by one place and seed 1. A reply that fails validation is asked again with the reason, up to 3 times. The rating is the mean of the valid answers.

## Running

From the repository root:

```sh
python3 scripts/flash_baseline.py show [TASK ...]                    # print the prompts and request counts; sends nothing
python3 scripts/flash_baseline.py check                              # a few tiny live requests
python3 scripts/flash_baseline.py task SETTING TASK [--run NAME] [--trials ID ...]
python3 scripts/flash_baseline.py run [SETTING ...]                  # every task, retried, then the report
python3 scripts/flash_baseline.py report

python3 scripts/qwen4max_baseline.py show [TASK ...]
python3 scripts/qwen4max_baseline.py task TASK [--run NAME] [--trials ID ...]
python3 scripts/qwen4max_baseline.py run
python3 scripts/qwen4max_baseline.py report
```

- `scripts/flash_baseline.py` takes the key from the project's `.env` and uses the Bailian pay-as-you-go endpoint. `scripts/qwen4max_baseline.py` goes through `scripts/qwen4max.py`, which reads `.env.qwen4max`.
- Every command runs as a named run, and its name is saved as `run.json` with the results. The reply cache answers only a resumed run: give an earlier run's name with `--run` to resume it. `run` retries a failed task under the same name, so a retry sends only what the failed try did not finish.

## Outputs

- qwen3.8-flash: `outputs/baselines/qwen3.8-flash/<setting>/<task>/`, with the ratings, per-trial records, scores, an example prompt and diagnostics. `report.md` in the parent folder compares the four settings with the flash main models on the same bootstrap draws.
- Qwen4-Max: `outputs/models/qwen4-max-thinking/<task>/baseline_written/`; the comparison with the main model is in `outputs/models/qwen4-max-thinking/comparison/baseline_written.md`.

## Relation to `../cocomao/`

`../cocomao/` is a second implementation of the same four qwen3.8-flash settings: `written_nothink` is B1, `logits_nothink` is B2, `logits_think` is B3 and `written_think` is B4. Its medium level uses the same thinking budget and sampling parameters. The two differ in how they were run:

- `../cocomao/` builds its requests in standalone scripts and saves per-sample CSVs.
- It samples each target 20 times per trial on Wu and Aboody and 3 times on Baker, against 3 written asks here.
- It adds a low thinking level with a budget of 1,024, and it also covers Baker 2.

The two give different ratings on some items, so say which implementation a number comes from.
