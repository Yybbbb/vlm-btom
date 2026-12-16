# Experiments and results

This page lists the numbers behind the main results of [the report](report.pdf). It follows the report's first research question: how well VLM-BToM matches human judgments, and whether it improves with a more capable VLM. It also covers the report's analysis of calibration and the compute that each run used. Format design, `decision_formats`, perception and the cognitive components are covered in [ablations.md](ablations.md). The design of VLM-BToM is set out in [proposal.md](proposal.md).

Every number on this page is copied from the report or from the result records of the run that its table names. Means over the six scopes appear only where the report gives them. In the tables, bold marks a paired difference whose 95% interval excludes zero.

## Pipeline versions and runs

The results come from two versions of the pipeline, v1 and v2. They differ in components 0 to 2, which design the formats, read the pictures and check the readings. Components 3 to 8 work the same way in both versions. Each run proposes its own states, priors and state scores in components 4 and 5, so the state spaces differ between runs. Every table below names the version and run it uses.

| Run | Pipeline | Backbone | Thinking | Started |
| --- | --- | --- | --- | --- |
| Qwen3.8 v2 | v2, batch `c03-main-2026-12-06b` | Qwen3.8 | on | 2026-12-06 |
| Qwen3.8 v2 with `decision_formats`, samples 1 and 2 | v2 with the `decision_formats` prompts, two full runs, states, priors and state scores taken from the v2 batch | Qwen3.8 | on | after the v2 batch |
| Qwen3.8 v1 | v1 | Qwen3.8 | on | 2026-12-03 |
| Qwen3.8 v1, thinking off | v1 | Qwen3.8 | off | 2026-12-02 |
| Qwen4 v1 | v1, the same code as the Qwen3.8 v1 runs | Qwen4 | on | 2026-12-04 |
| Direct querying | no pipeline, `src/baselines/yybbbb/` | Qwen3.8 in four settings, Qwen4 with written ratings | see Section 5 | 2026-12-06 for Qwen3.8, 2026-12-04 for Qwen4 |

The report's headline for Qwen3.8 comes from Qwen3.8 v2. Its results for Qwen4 and its comparison of thinking on and off come from v1. No v2 run exists for Qwen4 or without thinking.

Number of states that component 4 proposed in each run:

| Task | Qwen3.8 v1, thinking off | Qwen3.8 v1 | Qwen3.8 v2 | Qwen4 v1 |
| --- | --- | --- | --- | --- |
| Egg Hunt | 4 | 25 | 25 | 36 |
| Pirates | 9 | 16 | 36 | 36 |
| Wu 1 | 3 | 18 | 2 | 7 |
| Wu 2 | 3 | 48 | 6 | 7 |
| Baker Food Trucks | 18 | 36 | 36 | 36 |

## 1. Setup

### 1.1 Benchmarks

Five benchmarks give 158 trials and 560 items rated by people, grouped into six evaluation scopes. An item is one question about one trial, and its human value is the mean rating over participants. Baker Food Trucks counts as two scopes because its desire and belief questions use different scales. A second Baker experiment with 19 scenarios is not part of the evaluation.

| Scope | Source paper | Trials | Questions per trial | Items | Scale |
| --- | --- | --- | --- | --- | --- |
| Egg Hunt | Aboody et al. 2021 | 19 | 2: how much Sarah knows about the prize in the left field and in the right field | 38 | 0–100 |
| Pirates | Aboody and Jara-Ettinger 2020 | 18 | 2: how much the pirates knew about the treasure, how much information they think the map gives | 36 | 0–100 |
| Wu 1 | Wu et al. 2023, experiment 1 | 24 | 1: whether Blue intends to hinder or help Red | 24 | 0–100 |
| Wu 2 | Wu et al. 2023, experiment 2 | 24 | 1: as in Wu 1, with recursive interactions | 24 | 0–100 |
| Baker desires | Baker et al. 2017, experiment 1 | 73 | 3: how much Harold likes Korean, Lebanese and Mexican food | 219 | 1–7 |
| Baker beliefs | the same 73 trials | 3: whether Harold thought the hidden spot held the Lebanese truck, the Mexican truck or no truck | 219 | probabilities, normalized over the three |

### 1.2 Backbones and thinking

Qwen3.8 stands for `qwen3.8-flash` and Qwen4 for `qwen4-max`. With thinking on, Qwen3.8 has a thinking budget of 16,000 tokens. Qwen4 thinks at reasoning effort `high` with no budget. Its `max_tokens` counts thinking tokens, so the Qwen4 runs raise it by 131,072. With thinking on, sampling uses temperature 1.0, top_p 0.95, top_k 20, min_p 0 and presence_penalty 0. With thinking off, it uses temperature 0.7, top_p 0.8, top_k 20, min_p 0 and presence_penalty 1.5. The thinking switch therefore also changes the sampling parameters. In the v1 runs, each picture takes 1,058 image tokens on both backbones.

### 1.3 Default configuration

| Component | Default |
| --- | --- |
| 0, format design | For each trial the VLM designs five formats: positions, grid, scene_graph, predicates and everything. |
| 1, reading | The VLM fills each format K = 3 times, so a trial has up to 15 readings. |
| 2, rule checks | Code checks the structure, types and bounds of each reading. A reading with no value read is dropped. |
| 3, reading weights | Equal weights. |
| 4, states | Once per task, from the instructions and questions alone, the VLM lists variables and their levels. Code enumerates every combination as a state. |
| 5, priors and state scores | The VLM writes a prior for each level as a percentage and an answer to each question for each state. |
| 6, likelihood | For each reading, the VLM sees the task instructions, the reading and all states, without the pictures. In one reply it describes the behaviour and its alternatives, then writes a percentage for every state. A reading in which it finds no behaviour stays out of the posterior. |
| 7, inference | Code multiplies prior and likelihood with γ = 1, normalizes, and averages the readings' posteriors with equal weights. |
| 8, response | The five formats' posteriors are averaged with equal weights. The rating is the posterior mean of the state scores. |

If no reading of a trial is usable, the prior gives that trial's prediction. No trial of Qwen3.8 v2, Qwen3.8 v1 or Qwen4 v1 needed this.

### 1.4 Metrics and comparison points

- **Pearson r** between predictions and human item means, over the items of one scope. Its 95% interval comes from 10,000 bootstrap resamples of trials with seed 0.
- **Mean absolute error (MAE)** on each scope's own scale: points on 0–100, scale points on 1–7 for Baker desires and probability for Baker beliefs.
- **Scale-normalized MAE:** each scope's MAE as a percentage of its rating range of 100, 100, 100, 100, 6 and 1, averaged over the six scopes.
- **Paired differences** compute both rows on the same resampled trials.
- **Direct querying:** the same VLM sees what participants saw and writes each rating, without BToM. Section 5 gives the details.
- **Constant midpoint:** every item is predicted at the middle of its scale, and each Baker belief at 1/3. It has an MAE but no r.
- **Original models:** the r of each source paper's hand-crafted model, as that paper reports it. The papers report in different ways, so this comparison is rough. Baker gives the median of test r over 100,000 bootstrap splits of training and test trials. Egg Hunt computes r after z-scoring item means. Wu gives no interval for r, with an RMSE of 11.74 for Wu 1 and 27.81 for Wu 2. The papers give these intervals: Egg Hunt [0.92, 0.99], Pirates [0.74, 0.93], Baker desires [0.89, 0.92] and Baker beliefs [0.72, 0.85].
- **Human ceiling:** the split-half r of human ratings, corrected with the Spearman–Brown formula.

## 2. Main results

### 2.1 Means over the six scopes

| Row | Run | Mean r |
| --- | --- | --- |
| Human ceiling | split-half, corrected | 0.97 |
| Qwen4 VLM-BToM | Qwen4 v1 | 0.89 |
| Qwen3.8 VLM-BToM with `decision_formats` | Qwen3.8 v2 with `decision_formats`, mean of samples 1 and 2 | 0.87 |
| Original models | source papers | 0.86 |
| Qwen3.8 VLM-BToM | Qwen3.8 v2 | 0.84 |
| Qwen3.8 VLM-BToM | Qwen3.8 v1 | 0.83 |
| Qwen4 direct querying | written ratings, thinking, 2 asks per trial | 0.81 |
| Qwen3.8 direct querying | `written_think`, 3 asks per trial | 0.72 |
| Qwen3.8 VLM-BToM, thinking off | Qwen3.8 v1, thinking off | 0.52 |
| Qwen3.8 direct querying, thinking off | `written_nothink`, 3 asks per trial | 0.36 |

The constant midpoint predictor has a scale-normalized MAE of 20.8%.

### 2.2 Qwen3.8 by scope

Note: comparisons between Qwen3.8 v2 and direct querying give point values only; intervals pending.

Pearson r, with 95% intervals where the run gives them:

| Scope | VLM-BToM, Qwen3.8 v2 | Fitted γ, Qwen3.8 v2 | `decision_formats` sample 1 | `decision_formats` sample 2 | Direct querying, `written_think` | Original model | Human split-half r | Human ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.938 [0.90, 0.97] | 0.90 | 0.944 | 0.941 | 0.793 [0.69, 0.88] | 0.94 | 0.91 | 0.95 |
| Pirates | 0.851 [0.73, 0.95] | 0.86 | 0.917 | 0.907 | 0.530 [0.12, 0.88] | 0.86 | 0.98 | 0.99 |
| Wu 1 | 0.948 [0.89, 0.98] | 0.95 | 0.967 | 0.955 | 0.946 [0.89, 0.98] | 0.97 | 0.99 | 1.00 |
| Wu 2 | 0.742 [0.51, 0.88] | 0.72 | 0.822 | 0.879 | 0.745 [0.53, 0.89] | 0.72 | 0.98 | 0.99 |
| Baker desires | 0.777 [0.73, 0.82] | 0.78 | 0.757 | 0.763 | 0.736 [0.65, 0.81] | 0.91 | 0.93 | 0.96 |
| Baker beliefs | 0.770 [0.69, 0.84] | 0.81 | 0.790 | 0.826 | 0.554 [0.45, 0.65] | 0.78 | 0.84 | 0.91 |
| Mean, from the report | 0.84 | | 0.87, mean of both samples | | 0.72 | 0.86 | | 0.97 |

MAE on each scope's own scale:

| Scope | VLM-BToM, Qwen3.8 v2 | Fitted γ, Qwen3.8 v2 | `decision_formats` sample 1 | `decision_formats` sample 2 | Direct querying, `written_think` | Constant midpoint |
| --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 23.6 [22.0, 25.2] | 20.0 | 23.5 | 23.3 | 22.25 | 12.2 |
| Pirates | 17.4 [14.3, 20.4] | 10.2 | 17.6 | 17.1 | 20.87 | 24.2 |
| Wu 1 | 11.4 [8.4, 14.7] | 8.9 | 8.6 | 9.0 | 9.239 | 38.0 |
| Wu 2 | 17.4 [13.4, 21.5] | 16.4 | 14.9 | 14.0 | 18.04 | 24.9 |
| Baker desires | 0.675 [0.62, 0.73] | 0.65 | 0.673 | 0.682 | 1.02 | 1.13 |
| Baker beliefs | 0.046 [0.040, 0.053] | 0.039 | 0.044 | 0.043 | 0.1649 | 0.068 |

VLM-BToM raises the mean r on Qwen3.8 from 0.72 for direct querying to 0.84. Its r is higher than direct querying on Egg Hunt, Pirates, Baker desires and Baker beliefs. On Wu 1 and Wu 2 the two are close, at 0.948 against 0.946 and 0.742 against 0.745. Both `decision_formats` samples have a higher r than direct querying on every scope. Their mean of 0.87 is on par with the 0.86 of the original models. In the report, `decision_formats` raises r most on Wu 2, by 0.11, and on Pirates, by 0.06. VLM-BToM has a lower MAE than direct querying on Pirates, Wu 2 and both Baker scopes. Its MAE is higher on Egg Hunt and Wu 1. Section 4.3 explains the fitted γ columns.

### 2.3 Qwen4 by scope

All rows use Qwen4 v1 and direct querying with written ratings, thinking at `high` and 2 asks per trial. Differences are VLM-BToM minus direct querying.

| Scope | VLM-BToM r | Direct querying r | Δr | Original model | Human ceiling |
| --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.939 [0.91, 0.96] | 0.850 [0.75, 0.92] | **+0.089** [+0.033, +0.168] | 0.94 | 0.95 |
| Pirates | 0.822 [0.70, 0.91] | 0.730 [0.44, 0.92] | +0.092 [−0.058, +0.311] | 0.86 | 0.99 |
| Wu 1 | 0.952 [0.88, 0.99] | 0.940 [0.86, 0.99] | +0.012 [−0.051, +0.083] | 0.97 | 1.00 |
| Wu 2 | 0.878 [0.71, 0.96] | 0.807 [0.63, 0.93] | +0.071 [−0.017, +0.154] | 0.72 | 0.99 |
| Baker desires | 0.839 [0.80, 0.87] | 0.829 [0.78, 0.87] | +0.011 [−0.025, +0.047] | 0.91 | 0.96 |
| Baker beliefs | 0.913 [0.89, 0.93] | 0.706 [0.64, 0.77] | **+0.208** [+0.138, +0.279] | 0.78 | 0.91 |
| Mean, from the report | 0.89 | 0.81 | | 0.86 | 0.97 |

| Scope | VLM-BToM MAE | Direct querying MAE | ΔMAE | Constant midpoint |
| --- | --- | --- | --- | --- |
| Egg Hunt | 23.4 [21.8, 25.1] | 15.8 [12.9, 18.7] | **+7.68** [+4.60, +10.68] | 12.2 |
| Pirates | 15.0 [12.5, 17.6] | 13.2 [7.8, 19.4] | +1.81 [−3.17, +6.39] | 24.2 |
| Wu 1 | 19.1 [16.6, 21.8] | 9.1 [5.3, 13.7] | **+10.01** [+4.54, +14.77] | 38.0 |
| Wu 2 | 13.4 [10.2, 16.6] | 18.8 [11.8, 26.4] | −5.34 [−13.24, +1.74] | 24.9 |
| Baker desires | 0.54 [0.49, 0.58] | 0.83 [0.75, 0.92] | **−0.296** [−0.385, −0.208] | 1.13 |
| Baker beliefs | 0.030 [0.025, 0.034] | 0.083 [0.069, 0.098] | **−0.054** [−0.069, −0.039] | 0.068 |

VLM-BToM raises the mean r on Qwen4 from 0.81 for direct querying to 0.89. Its r is above direct querying on every scope. The paired interval excludes zero on Egg Hunt and Baker beliefs only. On Baker beliefs it reaches the human ceiling, at 0.913 against 0.9108. Its mean of 0.89 is above the 0.86 of the original models, mainly because of Wu 2 and Baker beliefs. Per scope, the original model's r lies inside the Qwen4 interval on Egg Hunt, Pirates, Wu 1 and Wu 2. It lies below the interval on Baker beliefs and above it on Baker desires. In MAE, VLM-BToM is better on both Baker scopes and worse on Egg Hunt and Wu 1, with intervals that exclude zero.

The Qwen4 mean of 0.89 comes from v1, and the Qwen3.8 mean of 0.84 comes from v2. Within v1 the comparison is 0.83 for Qwen3.8 against 0.89 for Qwen4, and Section 6 gives it per scope.

## 3. Thinking on versus off

All VLM-BToM rows in this section use v1, because v2 has no run without thinking. In v1 the thinking switch acts on every VLM request of VLM-BToM. With thinking on, component 4 also proposed many more states, as the table of states shows. A further v1 row turns thinking on for component 6 alone, with a budget of 3,000 tokens, and keeps it off elsewhere. That row was not run on Baker Food Trucks. Direct querying uses written ratings with 3 asks per trial.

r [95% interval] / MAE:

| Scope | VLM-BToM, thinking on | VLM-BToM, thinking off | VLM-BToM, thinking for the likelihood only | Direct querying, `written_think` | Direct querying, `written_nothink` |
| --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.94 [0.91, 0.97] / 20.2 | 0.83 [0.76, 0.90] / 8.3 | 0.93 [0.90, 0.96] / 6.4 | 0.793 [0.69, 0.88] / 22.25 | 0.577 [0.34, 0.78] / 25.33 |
| Pirates | 0.84 [0.73, 0.93] / 17.0 | 0.49 [0.13, 0.78] / 18.8 | 0.72 [0.38, 0.95] / 15.6 | 0.530 [0.12, 0.88] / 20.87 | 0.160 [−0.32, 0.57] / 36.22 |
| Wu 1 | 0.90 [0.79, 0.96] / 30.5 | 0.68 [0.39, 0.89] / 25.7 | 0.86 [0.68, 0.97] / 20.7 | 0.946 [0.89, 0.98] / 9.239 | 0.543 [0.23, 0.77] / 29.41 |
| Wu 2 | 0.72 [0.46, 0.88] / 23.6 | 0.44 [0.12, 0.69] / 26.6 | 0.62 [0.34, 0.82] / 21.4 | 0.745 [0.53, 0.89] / 18.04 | 0.359 [0.00, 0.65] / 41.55 |
| Baker desires | 0.78 [0.73, 0.82] / 0.68 | 0.30 [0.13, 0.45] / 1.45 | not run | 0.736 [0.65, 0.81] / 1.02 | 0.289 [0.12, 0.44] / 1.494 |
| Baker beliefs | 0.81 [0.74, 0.86] / 0.043 | 0.34 [0.17, 0.48] / 0.067 | not run | 0.554 [0.45, 0.65] / 0.1649 | 0.248 [0.10, 0.39] / 0.2038 |
| Mean r, from the report | 0.83 | 0.52 | | 0.72 | 0.36 |

Paired differences in r, and in MAE for VLM-BToM:

| Scope | VLM-BToM on − off: Δr | VLM-BToM on − off: ΔMAE | Direct querying on − off: Δr | VLM-BToM − direct querying, thinking on: Δr | VLM-BToM − direct querying, thinking off: Δr |
| --- | --- | --- | --- | --- | --- |
| Egg Hunt | **+0.112** [+0.056, +0.164] | **+11.94** [+9.34, +14.37] | **+0.22** [+0.04, +0.44] | **+0.15** [+0.06, +0.24] | **+0.25** [+0.07, +0.48] |
| Pirates | **+0.342** [+0.079, +0.677] | −1.84 [−5.35, +1.26] | **+0.37** [+0.12, +0.72] | +0.31 [−0.03, +0.71] | +0.33 [−0.12, +0.86] |
| Wu 1 | **+0.213** [+0.040, +0.455] | +4.80 [−2.70, +11.72] | **+0.40** [+0.19, +0.70] | −0.05 [−0.12, +0.00] | +0.14 [−0.09, +0.41] |
| Wu 2 | **+0.281** [+0.074, +0.514] | −2.94 [−9.97, +4.03] | **+0.39** [+0.16, +0.69] | −0.03 [−0.21, +0.13] | +0.08 [−0.15, +0.30] |
| Baker desires | **+0.472** [+0.343, +0.628] | **−0.767** [−0.846, −0.685] | **+0.45** [+0.32, +0.59] | +0.04 [−0.02, +0.10] | +0.02 [−0.14, +0.16] |
| Baker beliefs | **+0.465** [+0.325, +0.632] | **−0.024** [−0.031, −0.018] | **+0.31** [+0.16, +0.45] | **+0.26** [+0.17, +0.35] | +0.10 [−0.00, +0.19] |

Turning thinking off lowers the mean r of VLM-BToM on Qwen3.8 from 0.83 to 0.52. That is still above the 0.36 of direct querying without thinking. Thinking raises r on all six scopes, and every paired interval excludes zero. Thinking for the likelihood alone recovers most of the drop on the four scopes where it was run. This suggests that likelihood evaluation is the step that most needs reasoning. MAE does not follow r. Thinking raises the Egg Hunt MAE from 8.3 to 20.2 and lowers the MAE of both Baker scopes. Thinking also raises the r of written direct querying on every scope, with intervals that exclude zero. With thinking on, v1 VLM-BToM is ahead of direct querying on Egg Hunt and Baker beliefs with intervals that exclude zero. On Wu 1 and Wu 2 its point values are slightly below direct querying, and the intervals include zero.

Wu also scores r within the trials where Red fails and within those where Red succeeds. With thinking on, v1 VLM-BToM reaches 0.74 and 0.84 on Wu 1, and 0.45 and 0.73 on Wu 2. Without thinking it reaches 0.11 and 0.16 on Wu 1, and −0.07 and 0.07 on Wu 2. Without thinking, the model barely orders the trials within an outcome.

## 4. Calibration and error

### 4.1 MAE against the constant predictor

Qwen3.8 v2 has a lower MAE than the constant midpoint on five scopes. Its Egg Hunt MAE of 23.6 is above the constant's 12.2. Qwen4 v1 shows the same pattern, with an Egg Hunt MAE of 23.4. Direct querying has a higher MAE than the constant on Egg Hunt and Baker beliefs with both backbones.

### 4.2 Offsets and spread

In the report's scatter plot of Qwen3.8 v2, Egg Hunt follows the human ordering almost linearly. It sits about 20 points above the identity line. On Wu 2 the same run pulls extreme judgments toward the middle of the scale. The v1 runs record the mean and the spread across trials of each question, shown below. The offset is the mean prediction minus the human mean.

| Question | Human mean / SD | VLM-BToM, Qwen3.8 v1: mean (offset) / SD | VLM-BToM, Qwen4 v1: mean (offset) / SD | Direct querying, Qwen4: mean (offset) / SD |
| --- | --- | --- | --- | --- |
| Egg Hunt, left field | 44.8 / 14.8 | 65.0 (+20.2) / 12.3 | 67.0 (+22.2) / 10.5 | 36.3 (−8.5) / 25.6 |
| Egg Hunt, right field | 52.3 / 13.3 | 72.6 (+20.3) / 11.2 | 77.0 (+24.7) / 10.3 | 54.9 (+2.6) / 28.1 |
| Pirates, what the pirates knew | 51.8 / 24.4 | 48.5 (−3.2) / 8.8 | 52.7 (+0.9) / 12.9 | 38.3 (−13.4) / 20.6 |
| Pirates, information in the map | 50.9 / 26.9 | 54.0 (+3.1) / 10.1 | 66.8 (+15.9) / 11.7 | 60.8 (+9.9) / 21.8 |
| Wu 1 | 51.4 / 39.7 | 50.2 (−1.2) / 9.2 | 51.2 (−0.2) / 21.6 | 49.1 (−2.3) / 39.8 |
| Wu 2 | 58.1 / 28.9 | 50.9 (−7.2) / 2.6 | 54.3 (−3.8) / 19.2 | 48.9 (−9.2) / 41.3 |

The Egg Hunt offset traces back to the priors of component 5. Both v1 backbones give the largest prior share to the most extreme level. In that level Sarah saw where the prize was placed, and it scores 100. Qwen3.8 v1 gives that level 0.40 of the prior for the left field and 0.50 for the right. Qwen4 gives it 0.30 and 0.47. In the Egg Hunt trial that the report traces, the prior puts 27% of its mass on knowing both fields. With uniform priors, the Egg Hunt MAE falls from 20.2 to 4.8 on Qwen3.8 v1 and from 23.4 to 8.4 on Qwen4. Egg Hunt r goes from 0.94 to 0.93 on Qwen3.8 v1 and stays at 0.94 on Qwen4. [ablations.md](ablations.md) covers this prior ablation.

VLM-BToM predictions vary less across trials than human ratings on every question in the table. Qwen3.8 v1 has the smallest spread on Wu, at 9.2 on Wu 1 and 2.6 on Wu 2. Its Wu 2 states have only five distinct scores: 0, 46.7, 50, 53.3 and 100. The states with the largest priors score between 46.7 and 53.3. Its Wu 2 predictions therefore stay near 50 whatever the reading says. Written direct querying on Qwen3.8 has a spread of 37.1 on Wu 1 and 34.3 on Wu 2. This spread gives direct querying the lower Wu MAE against Qwen3.8 v1: 9.239 against 30.5 on Wu 1 and 18.04 against 23.6 on Wu 2. Direct querying on Qwen4 errs the other way. Its answers on the 0–100 scales are all multiples of 5, mostly of 10, with 10 to 13 distinct values per task. Its spread exceeds the human spread on Egg Hunt, Wu 2 and all six Baker questions.

### 4.3 Fitted likelihood temperature

The fitted γ row chooses γ from {1, 2, 4, 8, 16} for each trial, leaving that trial out. For each trial it takes the γ with the highest mean of 1 − MAE / scale range on the task's other trials, and the smaller γ on ties. This is the single temperature that the report fits on held-out data: each trial's γ is chosen on the other trials of its task. On Egg Hunt, Pirates and Wu 1 of Qwen3.8 v2 every trial takes the same γ. It sends no requests. A chosen γ above 1 sharpens the likelihoods. Each cell under "γ chosen" lists γ: number of trials.

| Scope | Qwen3.8 v2: γ chosen | Qwen3.8 v2: r / MAE | Qwen3.8 v1: γ chosen | Qwen3.8 v1: r / MAE | Qwen4 v1: γ chosen | Qwen4 v1: r / MAE |
| --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 8: 19 | 0.90 / 20.0 | 4: 19 | 0.91 / 19.2 | 8: 19 | 0.92 / 19.0 |
| Pirates | 8: 18 | 0.86 / 10.2 | 8: 18 | 0.85 / 11.2 | 4: 18 | 0.87 / 11.7 |
| Wu 1 | 2: 24 | 0.95 / 8.9 | 16: 24 | 0.91 / 10.5 | 16: 24 | 0.93 / 10.8 |
| Wu 2 | 2: 5, 4: 15, 8: 1, 16: 3 | 0.72 / 16.4 | 16: 24 | 0.76 / 14.8 | 4: 24 | 0.87 / 11.0 |
| Baker desires | 2: 39, 4: 34 | 0.78 / 0.65 | 2: 13, 4: 60 | 0.79 / 0.66 | 1: 73 | 0.84 / 0.54 |
| Baker beliefs | 2: 39, 4: 34 | 0.81 / 0.039 | 2: 13, 4: 60 | 0.86 / 0.035 | 1: 73 | 0.91 / 0.030 |

The fitted γ lowers the scale-normalized MAE of Qwen3.8 v2 by 2.6 percentage points without hurting the ordering, as the report states. MAE falls on all six scopes of Qwen3.8 v2. The mean r over the six scopes is 0.84 with and without the fitted γ, and r changes by at most 0.04 in any scope. In the v1 run with thinking, the fitted γ changes r by −0.03 to +0.05 per scope. At two decimals, r falls on Egg Hunt from 0.94 to 0.90 and on Wu 2 from 0.74 to 0.72. It rises on Pirates from 0.85 to 0.86 and on Baker beliefs from 0.77 to 0.81. It holds on Wu 1 and Baker desires. Every trial of Qwen3.8 v2 chooses a γ above 1, which suggests that its written likelihoods are too flat. Qwen4 chooses γ = 1 on all 73 Baker trials, so its Baker likelihoods need no sharpening. On Wu 1, Qwen3.8 v1 and Qwen4 both choose the largest candidate, 16, on all 24 trials. Sharpening does not remove the Egg Hunt offset. The Egg Hunt MAE stays at 20.0 on Qwen3.8 v2, 19.2 on Qwen3.8 v1 and 19.0 on Qwen4.

## 5. Direct querying in detail

Direct querying shows the VLM what participants saw: the participant instructions with their pictures, every frame of the trial, and the picture next to the questions. The questions use the wording that participants saw for that trial. The report's results for direct querying, on both backbones, come from `src/baselines/yybbbb/`. That package builds every request from this repository's task data. Its ratings are scored by the same code as those of VLM-BToM.

### 5.1 Four settings on Qwen3.8

| Setting | Thinking | How the rating is read | Asks per trial |
| --- | --- | --- | --- |
| `written_nothink` | off | One request asks every item of the trial, and the model writes a whole number on each item's scale in JSON. | 3, averaged |
| `written_think` | on, budget 16,000 | As above. | 3, averaged |
| `logits_nothink` | off | Each item becomes a choice between the two ends of its scale. The probability of the high end comes from the answer letter and is mapped onto the scale. | 2 per item, one per letter order, averaged |
| `logits_think` | on, budget 16,000 | As above, in two steps. A request with thinking gives the reasoning. The same request without thinking then continues after it for one token, where the letters are read. | 2 per item, each in two steps |

The three written asks use seeds 0, 1 and 2, and rotate the options of each Baker question group by one place each time. Each Baker belief possibility is asked as very likely or very unlikely, then normalized like the human ratings. Every trial has ratings in all four settings. Three answers needed a fallback. In one `logits_nothink` reading neither letter was among the top 5 candidates, and it counts as 0.5. In one `written_nothink` Baker trial all three possibilities got the lowest rating, and they count as equal. In one `logits_think` reading the reasoning was sampled again.

r [95% interval] / MAE:

| Scope | `written_nothink` | `written_think` | `logits_nothink` | `logits_think` |
| --- | --- | --- | --- | --- |
| Egg Hunt | 0.577 [0.34, 0.78] / 25.33 | 0.793 [0.69, 0.88] / 22.25 | 0.420 [0.22, 0.62] / 31.72 | 0.650 [0.47, 0.81] / 31.19 |
| Pirates | 0.160 [−0.32, 0.57] / 36.22 | 0.530 [0.12, 0.88] / 20.87 | 0.292 [−0.11, 0.62] / 30.13 | 0.507 [0.12, 0.83] / 34.71 |
| Wu 1 | 0.543 [0.23, 0.77] / 29.41 | 0.946 [0.89, 0.98] / 9.239 | 0.743 [0.48, 0.94] / 16.45 | 0.804 [0.59, 0.95] / 17.68 |
| Wu 2 | 0.359 [0.00, 0.65] / 41.55 | 0.745 [0.53, 0.89] / 18.04 | 0.491 [0.17, 0.74] / 25.51 | 0.654 [0.41, 0.83] / 27.55 |
| Baker desires | 0.289 [0.12, 0.44] / 1.494 | 0.736 [0.65, 0.81] / 1.02 | 0.062 [−0.09, 0.21] / 1.611 | 0.463 [0.33, 0.58] / 2.197 |
| Baker beliefs | 0.248 [0.10, 0.39] / 0.2038 | 0.554 [0.45, 0.65] / 0.1649 | 0.034 [−0.12, 0.18] / 0.1213 | 0.389 [0.28, 0.49] / 0.3493 |

Paired Δr between settings:

| Scope | Letter probabilities, on − off | Written − letter probabilities, thinking off | Written − letter probabilities, thinking on |
| --- | --- | --- | --- |
| Egg Hunt | +0.23 [−0.01, +0.48] | +0.16 [−0.18, +0.48] | +0.14 [−0.02, +0.31] |
| Pirates | **+0.22** [+0.00, +0.49] | −0.13 [−0.29, +0.02] | +0.02 [−0.08, +0.13] |
| Wu 1 | +0.06 [−0.06, +0.23] | −0.20 [−0.47, +0.03] | **+0.14** [+0.02, +0.31] |
| Wu 2 | +0.16 [−0.03, +0.42] | −0.13 [−0.32, +0.04] | +0.09 [−0.08, +0.30] |
| Baker desires | **+0.40** [+0.31, +0.50] | **+0.23** [+0.12, +0.34] | **+0.27** [+0.19, +0.37] |
| Baker beliefs | **+0.36** [+0.21, +0.52] | **+0.21** [+0.13, +0.30] | **+0.17** [+0.07, +0.27] |

Written ratings with thinking have the highest r of the four settings on every scope, and the report uses this setting. Written ratings beat letter probabilities on both Baker scopes with or without thinking, and on Wu 1 with thinking. With thinking, single letter readings are all below 0.05 or above 0.95. After the two letter orders are averaged, an item takes almost only the values 0, 0.5 and 1. This gives `logits_think` an MAE of 0.3493 on Baker beliefs, against 0.068 for the constant predictor. Without thinking, the readings depend on which end of the scale is labelled A. For the two orders, the mean probability of the high end is 0.20 against 0.13 on Egg Hunt, 0.40 against 0.20 on Pirates and 0.65 against 0.50 on Wu 2. Averaging the two orders is therefore needed.

### 5.2 What more asks could recover

Direct querying averages only a few asks, so sampling noise may lower its r. A rough estimate of the r with many asks starts from the correlation between asks. The Spearman–Brown formula turns it into the reliability of the mean, and r is divided by the square root of that reliability. The estimate assumes that the asks differ only by independent noise. On Baker the asks also rotate the options, so the estimate is a rough upper bound.

| Scope | Qwen3.8 `written_think`: r between asks | Qwen3.8: rough r with many asks | Qwen3.8 VLM-BToM, v2 | Qwen4 written: r between asks | Qwen4: rough r with many asks | Qwen4 VLM-BToM, v1 |
| --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.55 | 0.89 | 0.938 | 0.73 | 0.93 | 0.939 |
| Pirates | 0.79 | 0.55 | 0.851 | 0.80 | 0.77 | 0.822 |
| Wu 1 | 0.84 | 0.98 | 0.948 | 0.84 | 0.98 | 0.952 |
| Wu 2 | 0.66 | 0.81 | 0.742 | 0.77 | 0.87 | 0.878 |
| Baker desires | 0.77 | 0.77 | 0.777 | 0.88 | 0.86 | 0.839 |
| Baker beliefs | 0.73 | 0.59 | 0.770 | 0.74 | 0.76 | 0.913 |

By this estimate, more asks could lift direct querying above VLM-BToM on Wu 1 with both backbones, and on Wu 2 with Qwen3.8. VLM-BToM stays clearly ahead on Baker beliefs with both backbones, and on Pirates with Qwen3.8. A firmer comparison would need more asks per trial.

### 5.3 A second implementation

`src/baselines/cocomao/` implements the same four Qwen3.8 settings a second time. Its B1 is `written_nothink`, B2 is `logits_nothink`, B3 is `logits_think` and B4 is `written_think`. Its medium thinking level uses the same budget of 16,000 and the same sampling parameters. The two implementations differ in these ways:

- `src/baselines/cocomao/` builds its requests in standalone scripts and saves every sample as a CSV row.
- It samples each question 20 times per trial on Egg Hunt, Pirates, Wu 1 and Wu 2, and 3 times on Baker, against 3 written asks in `src/baselines/yybbbb/`.
- B2 and B3 swap which end of the scale is labelled A, and each order's samples are averaged first.
- It adds a low thinking level with a budget of 1,024 for B3 and B4.
- It also covers the second Baker experiment.

For the comparison, each item takes the mean of its samples, and Baker beliefs are normalized like the human ratings. Both implementations are scored by the same code on the same bootstrap draws. The tables give `src/baselines/yybbbb/` first and `src/baselines/cocomao/` second, at two decimals.

r, `yybbbb` / `cocomao`:

| Scope | B1, `written_nothink` | B2, `logits_nothink` | B3, `logits_think` | B4, `written_think` | B3, low budget | B4, low budget |
| --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.58 / 0.64 | 0.42 / 0.47 | 0.65 / 0.89 | 0.79 / 0.88 | 0.89 | 0.89 |
| Pirates | 0.16 / 0.51 | 0.29 / 0.33 | 0.51 / 0.67 | 0.53 / 0.71 | 0.66 | 0.71 |
| Wu 1 | 0.54 / 0.73 | 0.74 / 0.69 | 0.80 / 0.92 | 0.95 / 0.93 | 0.82 | 0.79 |
| Wu 2 | 0.36 / 0.68 | 0.49 / 0.47 | 0.65 / 0.73 | 0.74 / 0.81 | 0.65 | 0.48 |
| Baker desires | 0.29 / 0.03 | 0.06 / 0.13 | 0.46 / 0.58 | 0.74 / 0.63 | 0.50 | 0.53 |
| Baker beliefs | 0.25 / 0.12 | 0.03 / 0.24 | 0.39 / 0.38 | 0.55 / 0.51 | 0.36 | 0.36 |

Paired Δr, `cocomao` − `yybbbb`, and the correlation over items between the two implementations' predictions:

| Scope | B1 Δr | B2 Δr | B3 Δr | B4 Δr | Item r: B1 / B2 / B3 / B4 |
| --- | --- | --- | --- | --- | --- |
| Egg Hunt | +0.06 [−0.12, +0.28] | +0.05 [−0.34, +0.38] | **+0.24** [+0.07, +0.43] | **+0.09** [+0.02, +0.16] | 0.48 / 0.55 / 0.73 / 0.91 |
| Pirates | **+0.35** [+0.09, +0.71] | +0.03 [−0.10, +0.21] | **+0.16** [+0.05, +0.29] | **+0.19** [+0.05, +0.33] | 0.65 / 0.92 / 0.89 / 0.93 |
| Wu 1 | +0.19 [−0.04, +0.44] | −0.05 [−0.18, +0.08] | +0.11 [−0.03, +0.30] | −0.02 [−0.11, +0.06] | 0.69 / 0.90 / 0.79 / 0.92 |
| Wu 2 | **+0.32** [+0.05, +0.63] | −0.02 [−0.32, +0.27] | +0.08 [−0.12, +0.30] | +0.06 [−0.07, +0.21] | 0.33 / 0.60 / 0.69 / 0.74 |
| Baker desires | **−0.26** [−0.40, −0.11] | +0.07 [−0.01, +0.15] | **+0.12** [+0.04, +0.20] | **−0.11** [−0.18, −0.05] | 0.42 / 0.77 / 0.75 / 0.81 |
| Baker beliefs | −0.13 [−0.28, +0.01] | **+0.20** [+0.09, +0.32] | −0.01 [−0.14, +0.12] | −0.04 [−0.14, +0.04] | 0.45 / 0.62 / 0.52 / 0.80 |

The two implementations agree least on B1, written ratings without thinking, with an item correlation between 0.33 and 0.69. They also differ in MAE: B1 and B2 in `src/baselines/cocomao/` have an Egg Hunt MAE of 15.0 and 10.0, against 25.3 and 31.7 for `written_nothink` and `logits_nothink`. Part of the gap in r comes from the number of samples. Drawing 200 times from `src/baselines/cocomao/` as many samples as `src/baselines/yybbbb/` uses gives B4 a mean r of 0.79 on Egg Hunt, 0.69 on Pirates, 0.87 on Wu 1, 0.67 on Wu 2, 0.63 on Baker desires and 0.51 on Baker beliefs. With equal sample counts, B4 therefore matches `written_think` on Egg Hunt and stays higher on Pirates. It falls below `written_think` on the other four scopes. B3 often has to estimate the probability of one end of the scale: for 27% of readings on Egg Hunt, 24% on Pirates, 53% on Wu 1, 50% on Wu 2 and 43% on Baker Food Trucks. For `logits_think` the shares are 7%, 11%, 8%, 12% and 18%. Against the budget of 16,000, the low budget lowers B4 on Wu 2, Baker desires and Baker beliefs, and B3 on Baker desires, with intervals that exclude zero.

Against the second implementation, v1 VLM-BToM on Qwen3.8 gives these paired Δr:

| Scope | Thinking on − B4 | Thinking on − B3 | Thinking off − B1 | Thinking off − B2 |
| --- | --- | --- | --- | --- |
| Egg Hunt | **+0.06** [+0.01, +0.12] | +0.05 [−0.01, +0.11] | **+0.19** [+0.02, +0.40] | **+0.36** [+0.08, +0.69] |
| Pirates | +0.12 [−0.08, +0.40] | +0.17 [−0.07, +0.48] | −0.02 [−0.31, +0.32] | +0.17 [−0.22, +0.63] |
| Wu 1 | −0.04 [−0.16, +0.09] | −0.02 [−0.11, +0.07] | −0.05 [−0.22, +0.14] | −0.01 [−0.18, +0.15] |
| Wu 2 | −0.09 [−0.24, +0.03] | −0.01 [−0.17, +0.14] | **−0.24** [−0.53, −0.00] | −0.03 [−0.27, +0.20] |
| Baker desires | **+0.15** [+0.08, +0.22] | **+0.20** [+0.12, +0.28] | **+0.27** [+0.11, +0.42] | **+0.18** [+0.03, +0.30] |
| Baker beliefs | **+0.30** [+0.22, +0.39] | **+0.43** [+0.31, +0.57] | **+0.22** [+0.07, +0.37] | +0.11 [−0.04, +0.24] |

Against B3 and B4, v1 VLM-BToM with thinking is ahead on both Baker scopes with intervals that exclude zero. On Wu its point values are below both, and no interval excludes zero. The two implementations give different ratings on some items, so each number for direct querying should name its implementation.

## 6. Qwen4 against Qwen3.8 within v1

This comparison is within v1. Qwen3.8 v1 and Qwen4 v1 share the code, prompts, sampling parameters, picture resolution, data and scoring. They differ in the backbone and in the thinking setting, so the differences combine both. Qwen4 used about a third as many thinking tokens as Qwen3.8. The report's Qwen3.8 headline of 0.84 comes from v2 and is not part of this comparison. The table copies the comparison's values at two decimals, and differences are Qwen4 minus Qwen3.8.

| Scope | Qwen3.8 v1 r | Qwen4 v1 r | Δr | Qwen3.8 v1 MAE | Qwen4 v1 MAE | ΔMAE |
| --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.94 [0.91, 0.97] | 0.94 [0.91, 0.96] | −0.000 [−0.024, +0.022] | 20.2 | 23.4 [21.8, 25.1] | **+3.21** [+2.73, +3.72] |
| Pirates | 0.84 [0.73, 0.93] | 0.82 [0.70, 0.91] | −0.014 [−0.115, +0.079] | 17.0 | 15.0 [12.5, 17.6] | −1.96 [−5.02, +0.76] |
| Wu 1 | 0.90 [0.79, 0.96] | 0.95 [0.88, 0.99] | **+0.056** [+0.016, +0.111] | 30.5 | 19.1 [16.6, 21.8] | **−11.34** [−13.78, −8.58] |
| Wu 2 | 0.72 [0.46, 0.88] | 0.88 [0.71, 0.96] | **+0.159** [+0.038, +0.325] | 23.6 | 13.4 [10.2, 16.6] | **−10.22** [−15.43, −4.91] |
| Baker desires | 0.78 [0.73, 0.82] | 0.84 [0.80, 0.87] | **+0.063** [+0.033, +0.096] | 0.68 | 0.54 [0.49, 0.58] | **−0.143** [−0.192, −0.096] |
| Baker beliefs | 0.81 [0.74, 0.86] | 0.91 [0.89, 0.93] | **+0.104** [+0.049, +0.168] | 0.043 | 0.030 [0.025, 0.034] | **−0.013** [−0.018, −0.008] |
| Mean r, from the report | 0.83 | 0.89 | | | | |

Qwen4 improves r and MAE on Wu 1, Wu 2 and both Baker scopes, with intervals that exclude zero. No scope gets a significantly lower r. The only significant loss is the Egg Hunt MAE, which rises by 3.21. Within the trials where Red fails and within those where Red succeeds, Qwen4 reaches 0.84 and 0.96 on Wu 1 and 0.85 and 0.82 on Wu 2. Qwen3.8 v1 reaches 0.74 and 0.84 on Wu 1 and 0.45 and 0.73 on Wu 2. For Wu, Qwen4 lists one variable with 7 levels, from hindering to helping. This is the original model's variable on a finer scale. Qwen3.8 v1 splits Wu into three variables, which gives 18 states on Wu 1 and 48 on Wu 2. Per trial, Qwen4 lowers the error on 22 of 24 Wu 1 trials, 17 of 24 Wu 2 trials and 54 of 73 Baker trials. It raises the error on all 19 Egg Hunt trials. Qwen4 drops 39 readings, all because the service stopped generating the JSON reply. Qwen3.8 v1 drops 170 readings, 126 of which mark every entry as undetermined.

## 7. Compute

VLM-BToM sends about 40 requests per trial on Qwen3.8, against 3 for direct querying. On Qwen4 it sends about 35 per trial, against 2 for direct querying. The token counts come from the v1 runs and from the runs of direct querying. The records give no token counts for the v2 batch.

| Run | Requests | Input tokens, of which cached | Output tokens, of which thinking | Wall clock, requests at once |
| --- | --- | --- | --- | --- |
| VLM-BToM, Qwen3.8 v1, thinking off | 6,782 | 70.84M, 62.85M | 2.63M | n/a |
| VLM-BToM, Qwen3.8 v1 | 6,549 | 71.29M, 54.23M | 33.00M, 29.4M | 4 h 22 min, 32 |
| VLM-BToM, Qwen4 v1 | 5,540 | 63.58M, 53.70M | 13.04M, 9.73M | 5 h 39 min, 4 |
| Direct querying, Qwen3.8 `written_nothink` | 500 | 21.3M, 19.1M | 0.02M, 0 | 54 min for all four settings, 64 |
| Direct querying, Qwen3.8 `written_think` | 482 | 20.8M, 19.6M | 2.18M, 2.16M | as above |
| Direct querying, Qwen3.8 `logits_nothink` | 1,120 | 37.9M, 35.6M | ≈ 0 | as above |
| Direct querying, Qwen3.8 `logits_think` | 2,242 | 77.6M, 73.0M | 1.51M, 1.50M | as above |
| Direct querying, Qwen4 | 316 | 13.67M, 11.68M | 0.49M, 0.48M | 33 min, 4 |

- The VLM-BToM rows count what one complete run of the five tasks needs. The Qwen3.8 rows leave out the requests that propose states, priors and state scores, about a dozen per task.
- The Qwen3.8 rows of direct querying include pilot requests, and the Qwen4 row includes 6 small test requests.
- Baker Food Trucks takes about half of each VLM-BToM run.
- A Qwen4 request thinks for about 1,800 tokens on average, against about 4,500 for Qwen3.8. A Qwen4 request for direct querying thinks for about 1,500.
- In Qwen3.8 v1, 60 of 2,078 likelihood replies, about 3%, used the full thinking budget of 16,000.
- The service cache served about 93% of the input of Qwen3.8 direct querying and 85% of the input of Qwen4 direct querying, because requests for one trial share the instructions and frames.

## 8. Result files

- Run outputs are not part of this repository. Repeating a run with the commands in [Running experiments](../website/experiments.md) writes its ratings, per-trial records and summaries to `outputs/`.
- The samples of the second direct-querying implementation are the CSV files in [`src/baselines/cocomao/`](../src/baselines/cocomao/).
