# Ablations

This page reports the ablations of VLM-BToM.
It follows research questions RQ2 and RQ3 of the [report](report.pdf) and the report's table of component ablations.
[experiments.md](experiments.md) describes the benchmarks, the main results and direct querying.
[proposal.md](proposal.md) gives the plan behind the ablations.
Qwen3.8 stands for `qwen3.8-flash` and Qwen4 for `qwen4-max`.
Results are given per scope: Egg Hunt, Pirates, Wu 1, Wu 2, Baker desires and Baker beliefs.

## 1. How the ablations are run

The main model is the default VLM-BToM row: five formats, three readings per format, equal weights and γ = 1.
Each ablation replaces one part of it and keeps every other part.
Where possible, the ablation recomputes the main model's row from its saved replies, so the two rows differ only in the replaced part.
The likelihood ablation is the one exception, as section 4.3 explains.

Rows are scored by the Pearson correlation r with human item means and by the MAE on each scope's own scale.
Normalized MAE divides the MAE by the scope's rating range, which is 100 for the 0–100 scopes, 6 for Baker desires and 1 for Baker beliefs.
Differences use a paired bootstrap: each of 10,000 draws resamples the trials with seed 0, scores both rows on the same trials and subtracts them.
Brackets give 95% intervals, and bold marks a paired interval that excludes zero.
For components 4 to 7 a difference is the side where the VLM does the step minus the other side, so a negative Δr or a positive ΔMAE is the cost of handing the step to the VLM.
For thinking it is thinking on minus thinking off, and for `decision_formats` it is a sample minus its baseline.
The intervals cover the sampling of trials only and leave out the randomness of the service, which section 2.2 shows to be large.

### Pipeline versions and runs

Pipeline v1 is an earlier version of format design, reading and the rule checks, which are components 0 to 2.
Pipeline v2 changed these components and asked the VLM again for its states, priors and state scores.
The report's headline Qwen3.8 numbers come from v2.
Its table of component ablations, its thinking comparison and its Qwen4 numbers come from v1.

| Run | Pipeline | VLM | Thinking | Started | Sections |
| --- | --- | --- | --- | --- | --- |
| v1, thinking off | v1 | Qwen3.8 | Off for every request | 2026-12-02 | 5, 6 |
| v1, thinking on | v1 | Qwen3.8 | On for every request, budget 16,000 tokens | 2026-12-03 | 4, 6, 7 |
| v1, Qwen4 | v1 | Qwen4 | On for every request, effort `high`, no budget | 2026-12-04 | 7 |
| v2, batch `c03-main-2026-12-06b` | v2 | Qwen3.8 | On for every request, budget 16,000 tokens | 2026-12-06 | 2, 3, 5 |

Main rows of each run, as r / MAE:

| Scope | v1, thinking off | v1, thinking on | v1, Qwen4 | v2 |
| --- | --- | --- | --- | --- |
| Egg Hunt | 0.83 / 8.30 | 0.94 / 20.24 | 0.94 / 23.4 | 0.938 / 23.6 |
| Pirates | 0.49 / 18.82 | 0.84 / 16.97 | 0.82 / 15.0 | 0.851 / 17.4 |
| Wu 1 | 0.68 / 25.68 | 0.90 / 30.49 | 0.95 / 19.1 | 0.948 / 11.4 |
| Wu 2 | 0.44 / 26.59 | 0.72 / 23.65 | 0.88 / 13.4 | 0.742 / 17.4 |
| Baker desires | 0.30 / 1.446 | 0.78 / 0.679 | 0.84 / 0.54 | 0.777 / 0.675 |
| Baker beliefs | 0.34 / 0.067 | 0.81 / 0.043 | 0.91 / 0.030 | 0.770 / 0.046 |
| Mean r, from the report | 0.52 | 0.83 | 0.89 | 0.84 |

Run outputs are not part of this repository; the tables below are copied from them.

## 2. RQ2: formats

### 2.1 Single formats against the mix of five

Run: v2.
Values are r, read from Figure 4a of the report.
The last column is the mean of the two `decision_formats` samples of section 2.2.

| Scope | `positions` | `grid` | `scene_graph` | `predicates` | `everything` | All five mixed | Mixed, with `decision_formats` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.91 | 0.92 | 0.94 | 0.94 | 0.90 | 0.94 | 0.94 |
| Pirates | 0.62 | 0.84 | 0.54 | 0.78 | 0.86 | 0.85 | 0.91 |
| Wu 1 | 0.88 | 0.89 | 0.97 | 0.88 | 0.94 | 0.95 | 0.96 |
| Wu 2 | 0.68 | 0.65 | 0.69 | 0.70 | 0.72 | 0.74 | 0.85 |
| Baker desires | 0.71 | 0.74 | 0.70 | 0.69 | 0.80 | 0.78 | 0.76 |
| Baker beliefs | 0.67 | 0.74 | 0.70 | 0.68 | 0.76 | 0.77 | 0.81 |
| Mean | 0.75 | 0.80 | 0.76 | 0.78 | 0.83 | 0.84 | 0.87 |

No single format is best in every scope.
The scene graph leads on Wu 1 with r = 0.97 and falls to 0.54 on Pirates.
Mixing all five formats gives the highest mean of the first six columns without choosing a format for each task.

### 2.2 `decision_formats`

Run: v2, two new samples.
Code: [`decision_formats.py`](../src/vlmbtom/ablations_0_3/decision_formats.py).

`decision_formats` asks the formats and the readings to record observable facts that bear on an agent's choices.
It adds this passage to the prompt for format design, after the line that asks for each agent's observed action:

> Also include entries for the facts that bear on each agent's choices, read from the pictures by counting cells or steps and by checking lines of sight: the options an agent had at each point where it chose, and what each option would have cost (distances, steps, detours); what each action changed for another agent or for the goal (for example whether an object now blocks a route, and how a route's length changed); and what the agent could and could not see from where it stood at each such point. These entries record observable consequences and costs, not mental states.

It adds this sentence to the prompt for reading, before the line on undetermined observations:

> Fill the entries on an agent's options and their costs, on what an action changed for another agent or for the goal, and on what an agent could or could not see by working them out from the pictures: count cells and steps along each route, check whether a route is blocked and how its length changed, and check lines of sight from where the agent stood.

Both passages are the same for every task and format, name no task and use no ground truth.
Each sample designs five new formats for every trial and fills each one three times.
It reuses the v2 states, priors, state scores and likelihood prompt.
The two samples are complete runs, and none of the 785 formats designed in both came out identical.
The baseline is the v2 batch with a corrected retry that the samples also use.
When a reading repeated the format's description instead of filling its template, the retry names this fault and attaches the template.
This retry alone changes the main model's r by at most 0.003.

Results as r / MAE, γ = 1:

| Scope | v2 main model | Baseline, v2 with the retry | Sample 1 | Sample 2 |
| --- | --- | --- | --- | --- |
| Egg Hunt | 0.938 / 23.6 | 0.938 / 23.6 | 0.944 / 23.5 | 0.941 / 23.3 |
| Pirates | 0.851 / 17.4 | 0.854 / 17.4 | 0.917 / 17.6 | 0.907 / 17.1 |
| Wu 1 | 0.948 / 11.4 | 0.946 / 11.4 | 0.967 / 8.6 | 0.955 / 9.0 |
| Wu 2 | 0.742 / 17.4 | 0.741 / 17.6 | 0.822 / 14.9 | 0.879 / 14.0 |
| Baker desires | 0.777 / 0.675 | 0.780 / 0.670 | 0.757 / 0.673 | 0.763 / 0.682 |
| Baker beliefs | 0.770 / 0.046 | 0.769 / 0.046 | 0.790 / 0.044 | 0.826 / 0.043 |

Paired differences, each sample minus the baseline:

| Scope | Δr, sample 1 | Δr, sample 2 | ΔMAE, sample 1 | ΔMAE, sample 2 |
| --- | --- | --- | --- | --- |
| Egg Hunt | +0.006 [−0.007, 0.024] | +0.002 [−0.011, 0.020] | −0.06 [−0.43, 0.33] | −0.28 [−0.69, 0.08] |
| Pirates | +0.063 [−0.024, 0.169] | +0.053 [−0.023, 0.132] | +0.29 [−1.05, 1.61] | −0.29 [−1.37, 0.89] |
| Wu 1 | +0.022 [−0.006, 0.053] | +0.009 [−0.024, 0.042] | **−2.81** [−5.74, −0.34] | −2.36 [−5.80, 0.61] |
| Wu 2 | +0.082 [−0.007, 0.198] | **+0.139** [0.033, 0.309] | **−2.70** [−5.38, −0.27] | **−3.66** [−6.47, −1.00] |
| Baker desires | −0.023 [−0.051, 0.002] | −0.017 [−0.049, 0.013] | +0.003 [−0.028, 0.033] | +0.012 [−0.021, 0.046] |
| Baker beliefs | +0.021 [−0.031, 0.081] | **+0.057** [0.015, 0.110] | −0.002 [−0.004, 0.000] | **−0.003** [−0.005, −0.001] |

In both samples r rises in five of the six scopes, and Baker desires falls slightly.
The largest rises are on Wu 2 and Pirates.
The two samples run the same procedure and reach r = 0.822 and r = 0.879 on Wu 2, so the service's randomness is as large as these effects.
The report averages the two samples and compares them with the v2 main model.
On that basis `decision_formats` raises the mean r to 0.87, against 0.86 for the original hand-crafted models.
It helps most on Wu 2 and Pirates, raising r by 0.11 and 0.06.
The report takes this to suggest that recording costs and blocked passages points the likelihood step toward what matters for the agent's choice.
In the Wu 2 trial of the report's Figure 2, recording that the chokepoint was cleared and the length of the shortest route moves the posterior mass on Help from 0.37 to 0.59.
The expected rating there rises from 53.0 to 70.9, closer to the human mean of 80.1.

## 3. RQ3: perception

### 3.1 Hand-filled ground-truth readings

Run: v2, batch `c03-main-2026-12-06b`, a subset of 30 trials with six from each benchmark, drawn with a fixed seed.
Code: [`hand_filled_readings.py`](../src/vlmbtom/ablations_0_3/hand_filled_readings.py).

The formats the VLM designed for each trial were filled in by hand from the trial's ground truth, one reading per format.
Components 6 to 8 then ran on them as in the main model.
The Qwen3.8 side uses the batch's own readings of the same formats on the same trials.
Values are r, as plotted in Figure 4b of the report.

| Scope | Qwen3.8 readings | Hand-filled readings |
| --- | --- | --- |
| Egg Hunt | 0.967 | 0.965 |
| Pirates | 0.864 | 0.949 |
| Wu 1 | 0.965 | 0.960 |
| Wu 2 | 0.719 | 0.768 |
| Baker desires | 0.807 | 0.785 |
| Baker beliefs | 0.740 | 0.685 |
| All 30 trials pooled | 0.767 | 0.785 |

Hand-filled readings raise the pooled r by only 0.018.
Most of the gain comes from Pirates, where r rises by 0.085.
The report therefore names Pirates as the main visual bottleneck.
On both Baker scopes the hand-filled readings give a lower r in this subset.
Each scope rests on six trials, so the per-scope values are uncertain.

### 3.2 Spread of predictions from single readings

Run: v2, batch `c03-main-2026-12-06b`, the same 30 trials.
For each trial and question, each reading gives its own prediction, and the spread is the largest minus the smallest of them.
The table gives the mean spread in each scope's own units, as plotted in Figure 4c of the report.

| Scope | Hand-filled, one reading per format | Qwen3.8 reading 0 of the same formats | All Qwen3.8 readings, up to 15 |
| --- | --- | --- | --- |
| Egg Hunt, 0–100 | 6.591 | 7.295 | 13.970 |
| Pirates, 0–100 | 10.359 | 19.673 | 25.610 |
| Wu 1, 0–100 | 15.961 | 32.527 | 51.042 |
| Wu 2, 0–100 | 25.042 | 30.721 | 36.584 |
| Baker desires, 1–7 | 0.738 | 1.003 | 1.624 |
| Baker beliefs, probability | 0.043 | 0.042 | 0.074 |

Against all 15 Qwen3.8 readings, the spread is roughly twice the hand-filled spread, which is the comparison the report makes.
With the same number of readings on both sides, the Qwen3.8 spread still exceeds the hand-filled spread in five scopes and is level on Baker beliefs.
The report takes this spread as the motivation for averaging over readings.

### 3.3 Reweighting readings

Reweighting ablations replace the equal weights of a format's readings, as the [reading weights page](../website/code/reading-weights.md) describes.
[Render and compare](../website/code/render-and-compare.md) first translates each reading into the task's scene layout with a request that sees text only, as described in [scene translation](../website/code/scene-translation.md).
Code then redraws the trial's pictures from that scene and weights the reading by how closely the drawing matches the real pictures.
Other designs compare the scene with the other formats' readings or, as an oracle ceiling, with the true scene.
The report finds that render and compare changes the results only slightly relative to equal weights, in a direction that depends on the task.
It gives no numbers for this.
The other reweighting ablations have no reported results, as section 8 lists.

## 4. Cognitive components

Run: v1, thinking on, Qwen3.8.
Code: [`ablations_4_7`](../src/vlmbtom/ablations_4_7/).

Each row hands one component to the VLM instead of the original papers' states, uniform priors, the original planner on ground-truth readings, or exact Bayes in code.
The table is Table A1 of the report, with Δr / Δ normalized MAE in percentage points.

| Component | Egg Hunt | Pirates | Wu 1 | Wu 2 | Baker desires | Baker beliefs |
| --- | --- | --- | --- | --- | --- | --- |
| States | 0.00 / **+13.6** | **−0.03** / **+1.6** | −0.05 / **+19.5** | −0.03 / **+8.1** | **+0.06** / **−3.1** | **+0.05** / +0.2 |
| Priors | +0.01 / **+15.5** | 0.00 / **+1.5** | 0.00 / **−1.9** | 0.00 / **+0.3** | 0.00 / 0.0 | **+0.03** / **−0.2** |
| Likelihood | not run | not run | −0.03 / −0.5 | +0.07 / **−9.2** | **−0.06** / **+2.4** | −0.03 / **−5.6** |
| Posterior | 0.00 / **+0.8** | +0.02 / **−0.9** | **+0.04** / **−6.5** | +0.02 / **−2.5** | **+0.03** / **−1.3** | +0.03 / **−0.5** |

Significant changes in r stay within 0.06, while most components change the error.
The subsections below give both rows on each scope's own scale.

### 4.1 States

The VLM's variables are replaced by the original papers' variables, coarsened to a few levels.
The VLM still writes the priors and state scores for these states.
The likelihood is still the VLM's joint written percentages.

| Scope | Number of states, VLM / original | VLM states: r / MAE | Original states: r / MAE | Δr | ΔMAE |
| --- | --- | --- | --- | --- | --- |
| Egg Hunt | 25 / 25 | 0.94 / 20.24 | 0.94 / 6.63 | −0.000 [−0.026, +0.020] | **+13.60** [+11.23, +15.64] |
| Pirates | 16 / 16 | 0.84 / 16.97 | 0.87 / 15.39 | **−0.033** [−0.063, −0.004] | **+1.59** [+0.69, +2.42] |
| Wu 1 | 18 / 2 | 0.90 / 30.49 | 0.95 / 11.01 | −0.051 [−0.111, +0.004] | **+19.48** [+13.96, +24.24] |
| Wu 2 | 48 / 2 | 0.72 / 23.65 | 0.75 / 15.51 | −0.032 [−0.153, +0.084] | **+8.14** [+0.26, +16.17] |
| Baker desires | 36 / 48 | 0.78 / 0.679 | 0.72 / 0.865 | **+0.057** [+0.032, +0.081] | **−0.186** [−0.240, −0.132] |
| Baker beliefs | 36 / 48 | 0.81 / 0.043 | 0.76 / 0.041 | **+0.045** [+0.015, +0.081] | +0.002 [−0.002, +0.005] |

On Wu, Egg Hunt and Pirates the VLM's states mainly cost calibration.
On Wu the VLM listed variables that no question scores, which pulls the predictions toward the middle of the scale.
On Baker the VLM's states do better, partly because the coarsened original states give each truck two levels where the VLM's ranking of the trucks gives three.
In v2 the VLM listed new states, with 2 on Wu 1, 6 on Wu 2 and 36 on Pirates.

### 4.2 Priors

Each state's prior becomes one over the number of states, as in the original papers, and no request is sent.

| Scope | VLM priors: r / MAE | Uniform priors: r / MAE | Δr | ΔMAE |
| --- | --- | --- | --- | --- |
| Egg Hunt | 0.94 / 20.24 | 0.93 / 4.76 | +0.009 [−0.012, +0.034] | **+15.47** [+13.74, +16.93] |
| Pirates | 0.84 / 16.97 | 0.83 / 15.45 | +0.002 [−0.004, +0.008] | **+1.52** [+0.21, +2.65] |
| Wu 1 | 0.90 / 30.49 | 0.90 / 32.38 | +0.001 [−0.003, +0.005] | **−1.89** [−2.38, −1.34] |
| Wu 2 | 0.72 / 23.65 | 0.72 / 23.35 | −0.002 [−0.007, +0.001] | **+0.29** [+0.07, +0.52] |
| Baker desires | 0.78 / 0.679 | 0.78 / 0.677 | −0.003 [−0.007, +0.001] | +0.002 [−0.004, +0.008] |
| Baker beliefs | 0.81 / 0.043 | 0.78 / 0.045 | **+0.031** [+0.018, +0.046] | **−0.002** [−0.002, −0.001] |

r changes significantly only on Baker beliefs, where the VLM's prior is better.
On Egg Hunt the VLM gives 40 to 50% of the prior to the level of having seen the prize egg placed.
Uniform priors lower the Egg Hunt MAE from 20.24 to 4.76.
Qwen4 shows the same pattern: uniform priors lower its Egg Hunt MAE from 23.4 to 8.4, as section 7 shows.
These ablations on both backbones support the report's reading that the upward bias on Egg Hunt in its Figure A1 comes from the VLM's priors.
Figure A1 shows the v2 run, and no prior ablation was run on v2.

### 4.3 Likelihood

The original planner can read neither the VLM's readings nor its states.
This ablation therefore starts from the original model on ground-truth readings and hands only the likelihood to the VLM.
The VLM writes its joint likelihood 15 times on each ground-truth reading with the states shuffled, and the 15 posteriors are averaged.
For Wu the original row uses the predictions published with the original code, which reproduce the papers' r of 0.97 and 0.72.
For Baker it runs the authors' MATLAB code in GNU Octave on 48 coarsened states, with the β = 2.5 that the original analysis chose against human ratings.
Egg Hunt and Pirates are not run, because only the original models' predictions are available, without their code.

| Scope | Original planner: r / MAE | VLM likelihood: r / MAE | Δr | ΔMAE |
| --- | --- | --- | --- | --- |
| Wu 1 | 0.97 / 8.84 | 0.95 / 8.29 | −0.027 [−0.114, +0.030] | −0.55 [−5.54, +5.29] |
| Wu 2 | 0.72 / 22.10 | 0.80 / 12.86 | +0.073 [−0.136, +0.264] | **−9.23** [−17.08, −1.21] |
| Baker desires | 0.80 / 0.681 | 0.75 / 0.825 | **−0.055** [−0.103, −0.008] | **+0.144** [+0.035, +0.249] |
| Baker beliefs | 0.78 / 0.097 | 0.76 / 0.042 | −0.026 [−0.144, +0.122] | **−0.056** [−0.073, −0.039] |

| Baker row | Desires: r / MAE | Beliefs: r / MAE |
| --- | --- | --- |
| Original model, full, as published | 0.91 / 0.638 | 0.78 / 0.060 |
| Original model, coarsened to 48 states | 0.80 / 0.681 | 0.78 / 0.097 |
| Coarsened, with the VLM likelihood | 0.75 / 0.825 | 0.76 / 0.042 |

On Wu the VLM likelihood is not worse than the planner in r.
It lowers the Wu 2 MAE from 22.10 to 12.86.
On Baker desires it is worse in both r and MAE.
On Baker its posteriors are much flatter, with a median probability of 0.05 on the top state against 0.17 for the planner.
The proposal expected the likelihood to be the costliest component to hand over, above all on Baker.
A cost in both r and MAE appears on Baker desires only.
Coarsening alone lowers the original model's Baker desires r from 0.91 to 0.80.

### 4.4 Posterior

The VLM sees each reading, the list of states and their priors, and writes the posterior directly, with one request per reading as in the main model.

| Scope | Posterior written by the VLM: r / MAE | Exact Bayes: r / MAE | Δr | ΔMAE |
| --- | --- | --- | --- | --- |
| Egg Hunt | 0.94 / 21.02 | 0.94 / 20.24 | −0.001 [−0.015, +0.013] | **+0.78** [+0.31, +1.26] |
| Pirates | 0.85 / 16.03 | 0.84 / 16.97 | +0.019 [−0.005, +0.049] | **−0.94** [−1.56, −0.36] |
| Wu 1 | 0.93 / 24.03 | 0.90 / 30.49 | **+0.036** [+0.004, +0.073] | **−6.46** [−8.37, −4.48] |
| Wu 2 | 0.74 / 21.13 | 0.72 / 23.65 | +0.017 [−0.049, +0.090] | **−2.51** [−4.53, −0.55] |
| Baker desires | 0.81 / 0.599 | 0.78 / 0.679 | **+0.032** [+0.010, +0.054] | **−0.079** [−0.106, −0.053] |
| Baker beliefs | 0.84 / 0.038 | 0.81 / 0.043 | +0.028 [−0.002, +0.065] | **−0.005** [−0.008, −0.003] |

The posterior written by the VLM is not significantly worse in r on any scope.
It lowers the MAE on five of the six scopes.
Per reading, the two posteriors have median correlations of 0.98 on Egg Hunt, 0.93 on Pirates, 0.88 on Baker, 0.76 on Wu 1 and 0.58 on Wu 2.
The report takes this to suggest that the gain over direct querying comes from the BToM decomposition rather than from computing Bayes' rule in code.

## 5. Likelihood designs and other inference choices

### 5.1 Ways of writing the likelihood

Run: v1, thinking off.
Code page: [from behavior to a rating](../website/code/bayesian-inference.md).

| Name | What the VLM does for each reading |
| --- | --- |
| `joint_percent`, the main model | One request lists every state, and the VLM writes the behavior, its alternatives and a percent from 1 to 99 for each state |
| `joint_percent_thinking` | The same request with thinking on at a budget of 3,000 tokens, while every other component stays without thinking |
| `verbal_levels` | One thinking request lists every state, and each state gets one of five named levels, from very unlikely at 0.05 to very likely at 0.95 |
| `yes_no` | One question per state asks whether the agent would act as described, read from the answer-letter probabilities in two option orders, without thinking |

Cells give r [95% interval] / MAE, with intervals from a bootstrap of each row alone.

| Scope | `joint_percent` | `joint_percent_thinking` | `verbal_levels` | `yes_no` |
| --- | --- | --- | --- | --- |
| Egg Hunt | 0.83 [0.76, 0.90] / 8.3 | 0.93 [0.90, 0.96] / 6.4 | 0.92 [0.89, 0.95] / 6.8 | 0.51 [0.27, 0.71] / 16.6 |
| Pirates | 0.49 [0.13, 0.78] / 18.8 | 0.72 [0.38, 0.95] / 15.6 | 0.64 [0.31, 0.90] / 17.0 | 0.08 [−0.39, 0.51] / 25.2 |
| Wu 1 | 0.68 [0.39, 0.89] / 25.7 | 0.86 [0.68, 0.97] / 20.7 | 0.86 [0.69, 0.97] / 20.9 | 0.65 [0.35, 0.89] / 30.3 |
| Wu 2 | 0.44 [0.12, 0.69] / 26.6 | 0.62 [0.34, 0.82] / 21.4 | 0.61 [0.32, 0.81] / 21.2 | 0.52 [0.26, 0.72] / 24.6 |
| Baker desires | 0.30 [0.13, 0.45] / 1.45 | not run | 0.72 [0.66, 0.77] / 1.45 | 0.16 [−0.02, 0.33] / 1.51 |
| Baker beliefs | 0.34 [0.17, 0.48] / 0.067 | not run | 0.66 [0.54, 0.75] / 0.067 | 0.27 [0.14, 0.39] / 0.073 |

The two designs that think on this step give a higher r than `joint_percent` on every scope where they ran.
`yes_no` has the lowest r on five of the six scopes.
With thinking on for every request, `joint_percent_thinking` would differ from the main model only in its budget, so it was run with thinking off only.

### 5.2 Likelihood temperature γ

Each reading's posterior raises the likelihood to the power γ before multiplying by the prior.
The main model takes γ = 1.
The ablation `fitted_gamma` lets each trial take the γ in {1, 2, 4, 8, 16} that best fits all other trials by one minus the MAE over the scale range.
This is the single temperature that the report fits on held-out data: each trial's γ is chosen on the other trials of its task.
On Egg Hunt, Pirates and Wu 1 every trial takes the same γ, and on Wu 2 and Baker the choice varies across trials.
Run: v2.
Cells give r / MAE, and the last column gives γ: number of trials.

| Scope | γ = 1 | γ fitted, leaving each trial out | γ chosen |
| --- | --- | --- | --- |
| Egg Hunt | 0.94 / 23.6 | 0.90 / 20.0 | 8: 19 |
| Pirates | 0.85 / 17.4 | 0.86 / 10.2 | 8: 18 |
| Wu 1 | 0.95 / 11.4 | 0.95 / 8.9 | 2: 24 |
| Wu 2 | 0.74 / 17.4 | 0.72 / 16.4 | 2: 5, 4: 15, 8: 1, 16: 3 |
| Baker desires | 0.78 / 0.67 | 0.78 / 0.65 | 2: 39, 4: 34 |
| Baker beliefs | 0.77 / 0.046 | 0.81 / 0.039 | 2: 39, 4: 34 |

Every chosen γ is above 1.
Sharpening the likelihood lowers the MAE in every scope.
The report finds that fitting γ lowers the mean normalized MAE of Qwen3.8 by 2.6 percentage points without hurting the ordering.
The mean r over the six scopes is 0.84 with and without the fitted γ, and r changes by at most 0.04 in any scope.
In the v1 run with thinking, the fitted γ changes r by −0.03 to +0.05 per scope.
In the v1 run without thinking, fitting γ leaves r about the same except for `yes_no`, whose r falls on Wu 2 from 0.52 to 0.38.
There it lowers the MAE of `joint_percent_thinking` from 15.6 to 11.8 on Pirates and from 20.7 to 13.0 on Wu 1.

### 5.3 Readings that show no behavior

The likelihood step can judge that a reading does not show the agent's behavior.
The main model leaves such readings out of the posterior.
The ablation `no_behaviour_as_prior` keeps them with equal likelihoods, so their posterior equals the prior.
In the v1 run without thinking there were 9 such readings on Egg Hunt, 42 on Pirates, 2 on Wu 1, 3 on Wu 2 and 23 on Baker.
Leaving them out raised r by 0.005 to 0.013 and lowered the MAE by at most 0.5, far less than the width of the intervals.
With thinking on, the v1 run had 2 such readings over the five tasks.
The v2 run and the Qwen4 run had none, so the ablation equals the main model there.

## 6. Thinking

Run: v1, thinking off against v1, thinking on, both Qwen3.8.
Code: [`thinking.py`](../src/vlmbtom/ablations_4_7/thinking.py).

The two rows are complete main models that differ only in whether every VLM request thinks first.
Components 0 to 6 change together, so the difference belongs to the whole model.
The middle column is `joint_percent_thinking` from section 5.1, which thinks only on the likelihood step.
Cells give r / MAE, and the differences are thinking on minus thinking off.

| Scope | Off for every request | On for the likelihood only | On for every request | Δr | ΔMAE |
| --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.83 / 8.30 | 0.93 / 6.4 | 0.94 / 20.24 | **+0.112** [+0.056, +0.164] | **+11.94** [+9.34, +14.37] |
| Pirates | 0.49 / 18.82 | 0.72 / 15.6 | 0.84 / 16.97 | **+0.342** [+0.079, +0.677] | −1.84 [−5.35, +1.26] |
| Wu 1 | 0.68 / 25.68 | 0.86 / 20.7 | 0.90 / 30.49 | **+0.213** [+0.040, +0.455] | +4.80 [−2.70, +11.72] |
| Wu 2 | 0.44 / 26.59 | 0.62 / 21.4 | 0.72 / 23.65 | **+0.281** [+0.074, +0.514] | −2.94 [−9.97, +4.03] |
| Baker desires | 0.30 / 1.446 | not run | 0.78 / 0.679 | **+0.472** [+0.343, +0.628] | **−0.767** [−0.846, −0.685] |
| Baker beliefs | 0.34 / 0.067 | not run | 0.81 / 0.043 | **+0.465** [+0.325, +0.632] | **−0.024** [−0.031, −0.018] |

Turning thinking off for every request lowers the mean r from 0.83 to 0.52, still above the 0.36 of direct querying without thinking.
Thinking raises r significantly on all six scopes, by more than any component ablation of section 4 changes it.
It lowers the MAE on both Baker scopes and raises it on Egg Hunt.
The Egg Hunt rise matches the prior problem of section 4.2.
Without thinking, r within the Wu trials where red fails and within those where red succeeds stays near zero, at 0.11 and 0.16 on Wu 1 and −0.07 and 0.07 on Wu 2.
Thinking on the likelihood step alone recovers most of the drop on Egg Hunt, Pirates, Wu 1 and Wu 2.
With thinking on this step only, at a budget of 3,000 tokens, r is 0.93, 0.72, 0.86 and 0.62 on these four scopes.
With thinking off it is 0.83, 0.49, 0.68 and 0.44, and with thinking on every request 0.94, 0.84, 0.90 and 0.72.
The report takes this to suggest that likelihood evaluation is the step that most needs reasoning.

## 7. Qwen4

Run: v1, Qwen4, compared with v1, thinking on, Qwen3.8.
Qwen4 replaces Qwen3.8 in every request of the v1 pipeline.
It thinks at effort `high` with no budget, so differences between the backbones mix the model and the thinking setting.

### 7.1 Uniform priors

| Scope | VLM priors: r / MAE | Uniform priors: r / MAE | Δr | ΔMAE |
| --- | --- | --- | --- | --- |
| Egg Hunt | 0.94 / 23.4 | 0.94 / 8.4 | −0.006 [−0.038, +0.027] | **+15.02** [+14.54, +15.46] |
| Pirates | 0.82 / 15.0 | 0.86 / 11.9 | **−0.039** [−0.068, −0.019] | **+3.11** [+1.14, +4.79] |
| Wu 1 | 0.95 / 19.1 | 0.95 / 16.6 | −0.001 [−0.004, +0.001] | **+2.57** [+2.03, +3.00] |
| Wu 2 | 0.88 / 13.4 | 0.88 / 13.3 | −0.000 [−0.001, +0.001] | **+0.14** [+0.04, +0.23] |
| Baker desires | 0.84 / 0.54 | 0.83 / 0.55 | **+0.006** [+0.003, +0.009] | **−0.012** [−0.018, −0.006] |
| Baker beliefs | 0.91 / 0.030 | 0.88 / 0.041 | **+0.033** [+0.007, +0.065] | **−0.011** [−0.015, −0.007] |

As with Qwen3.8, the prior mainly affects calibration.
Qwen4 does not write better priors than Qwen3.8.
Qwen4 also gives the largest prior share on Egg Hunt to having seen the prize placed, 0.30 for the left field and 0.47 for the right.
Uniform priors lower its Egg Hunt MAE from 23.4 to 8.4, below the 12.2 of a constant prediction at the scale midpoint.

### 7.2 Likelihood temperature γ

Cells give r / MAE, and the γ columns give γ: number of trials.

| Scope | Qwen4, γ = 1 | Qwen4, γ fitted | Qwen4, γ chosen | Qwen3.8, γ = 1 | Qwen3.8, γ fitted | Qwen3.8, γ chosen |
| --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.94 / 23.4 | 0.92 / 19.0 | 8: 19 | 0.94 / 20.2 | 0.91 / 19.2 | 4: 19 |
| Pirates | 0.82 / 15.0 | 0.87 / 11.7 | 4: 18 | 0.84 / 17.0 | 0.85 / 11.2 | 8: 18 |
| Wu 1 | 0.95 / 19.1 | 0.93 / 10.8 | 16: 24 | 0.90 / 30.5 | 0.91 / 10.5 | 16: 24 |
| Wu 2 | 0.88 / 13.4 | 0.87 / 11.0 | 4: 24 | 0.72 / 23.6 | 0.76 / 14.8 | 16: 24 |
| Baker desires | 0.84 / 0.54 | 0.84 / 0.54 | 1: 73 | 0.78 / 0.68 | 0.79 / 0.66 | 2: 13, 4: 60 |
| Baker beliefs | 0.91 / 0.030 | 0.91 / 0.030 | 1: 73 | 0.81 / 0.043 | 0.86 / 0.035 | 2: 13, 4: 60 |

Every Baker trial keeps γ = 1 for Qwen4.
Wu 1 still takes the largest candidate, γ = 16, for every trial.

### 7.3 Single formats and states

Cells give r as Qwen4 / Qwen3.8, γ = 1.

| Scope | `positions` | `grid` | `scene_graph` | `predicates` | `everything` | All five mixed |
| --- | --- | --- | --- | --- | --- | --- |
| Egg Hunt | 0.93 / 0.93 | 0.92 / 0.95 | 0.93 / 0.92 | 0.93 / 0.93 | 0.93 / 0.93 | 0.94 / 0.94 |
| Pirates | 0.80 / 0.80 | 0.84 / 0.56 | 0.82 / 0.74 | 0.69 / 0.75 | 0.85 / 0.87 | 0.82 / 0.84 |
| Wu 1 | 0.93 / 0.85 | 0.91 / 0.82 | 0.98 / 0.75 | 0.95 / 0.80 | 0.94 / 0.78 | 0.95 / 0.90 |
| Wu 2 | 0.84 / 0.45 | 0.76 / 0.77 | 0.83 / 0.49 | 0.88 / 0.72 | 0.77 / 0.62 | 0.88 / 0.72 |
| Baker desires | 0.83 / 0.73 | 0.84 / 0.74 | 0.83 / 0.76 | 0.84 / 0.70 | 0.82 / 0.74 | 0.84 / 0.78 |
| Baker beliefs | 0.90 / 0.74 | 0.91 / 0.77 | 0.90 / 0.79 | 0.91 / 0.79 | 0.89 / 0.74 | 0.91 / 0.81 |

Qwen4's single formats differ much less from one another than Qwen3.8's, so mixing them gains less.
For Qwen3.8 the mix beats every single format on Wu 1 and both Baker scopes.
For Qwen4 the mix is close to the best single format in every scope.
On Wu, Qwen4 lists a single variable with 7 levels, from hindering fully to helping fully, which is the original help or hinder variable with finer levels.
Qwen3.8 split the same judgment into three variables, with 18 states on Wu 1 and 48 on Wu 2.
With its own states Qwen4 reaches r = 0.95 on Wu 1, which Qwen3.8 reached only with the original states of section 4.1.

## 8. Implemented without reported results

The code implements these ablations, but neither the report nor this page has results for them.

| Ablation | Component | What it replaces | Code page |
| --- | --- | --- | --- |
| `value_score` | 0 | The equal mixing of formats, by weighting or picking formats with the value score V(R) = log P(a ∣ R) − λ C(R) | [format choice](../website/code/reading-weights.md) |
| `rating_agreement` | 0 | The equal mixing of formats, by picking the format whose readings' direct ratings agree best with `everything` | [rating-agreement choice](../website/code/format-choice.md) |
| `rule_check` | 2 | Equal reading weights, by rules the VLM writes for each trial and answers for each reading | [rule check](../website/code/rule-check.md) |
| `picture_agreement` | 3 | Equal reading weights, by the VLM's yes or no on each claim of a reading against the pictures | [picture agreement](../website/code/picture-agreement.md) |
| `whole_reading_match` | 3 | Equal reading weights, by the probability that the VLM says the whole reading matches the pictures | [whole-reading match](../website/code/whole-reading-match.md) |
| `behaviour_explanation` | Reading weights | Equal reading weights, by each reading's marginal likelihood of the behavior | [reading weights](../website/code/reading-weights.md) |
| Rule check combined with a component 3 check | 2 and 3 | Equal reading weights, by the product of the two weights | [combinations](../website/code/reading-weights.md) |
| Grading of scene translation | 3 | No model row: it scores the translator against the true scene, also for the hand-filled readings | [scene translation](../website/code/scene-translation.md) |
| `state_scores_by_probability` | 4 | State scores written by the VLM, by scores read from answer-letter probabilities | [from behavior to a rating](../website/code/bayesian-inference.md) |

Render and compare has a result in words only, given in section 3.3.
The likelihood ablation was not run on Egg Hunt and Pirates, as section 4.3 explains.
