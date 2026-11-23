# Measuring tools and scoring

| Tool | Default inputs |
| --- | --- |
| `forced_choice` | Cache-only frames baseline, scene text and every candidate text. |

The task runner averages usable quantity proposals per trial and question. Run `python -m vlmbtom.commands.infer_mental_states <task>` on the saved format-choice readings. The inference summary reports point estimates and finite trial–question counts on development and the whole split size on held-out runs. Bootstrap intervals accompany estimates in `metrics.json`. [Inference inputs](bayesian-inference.md)

## Readouts

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `inputs.py` | `inputs`, `response_screen` | Build each rating prompt from the selected input and attach the shared response picture when the task supplies one. |
| `forced_choice.py` | `choices`, `header`, `rate` | Average two option orders to map endpoint choices to a rating. For a distribution, score all options together. |
| `bayesian.py` | `prepare`, `rate` | Judge weighted readings and return state-group likelihoods, posteriors and marginal likelihoods. |

Missing input blocks yield the scale midpoint or uniform group probabilities.

## Candidate selection

| Usefulness | Calculation on development trials and questions |
| --- | --- |
| `development_fit` | One minus mean absolute error in units of the scale range. Distribution questions use probabilities. |

Rank nonempty candidates by mean fit, breaking ties by fewer entries and then name. Leave-one-out mean fit excludes the test trial. Eligibility and entry-count ties use all trial schemas. Fit excludes `everything`.

## Participant comparisons

The direct run requests paired contrasts against the frame baseline for rated fit winners and their picture-plus-text inputs. Inference requests no paired contrasts. Align human means and references by trial and query. For distribution groups, subtract the scale minimum and divide by the within-group sum. Use 10,000 bootstrap draws of whole trials for paired correlation and MAE differences, and use 1,000 participant splits to estimate agreement.

| Module | Entry points | Inputs → outputs |
| --- | --- | --- |
| `metrics.py` | `corrected_correlation`, `participant_halves`, `participant_means` | Average available ratings per question and split participants into halves to estimate agreement. |
| `scoring.py` | `score` | Compare each predictor with human judgments and estimate their difference using shared bootstrap trial indices and each predictor’s own finite observations. |
