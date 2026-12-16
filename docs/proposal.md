# VLM-BToM: the project as carried out

This document describes the VLM-BToM project as it was carried out.
It states the problem, the model, the research questions, the benchmarks, the comparison points and the metrics.
Results are in [experiments.md](experiments.md) and [ablations.md](ablations.md), and the full analysis is in [the report](report.pdf).
Section 8 says which version of the code produced each result.
Qwen3.8 means the model `qwen3.8-flash` and Qwen4 means `qwen4-max`, both used through an API.

## 1. Problem and motivation

People infer what others want, believe, know and intend from brief observations of their behaviour.
This ability is called Theory of Mind (ToM).
Bayesian Theory of Mind (BToM) models it as Bayesian inverse planning over a model of an approximately rational agent.
BToM models fit human judgments closely.
Each task, however, needs a hand-coded scene encoding, hypothesis space, prior and planner.
Vision-language models (VLMs) work on raw images without task-specific engineering.
Asked directly, a VLM maps pictures to answers without a model of the agent.
Its answers often diverge from human judgments.
The project asks whether a VLM can supply the parts of a BToM model that are usually hand-coded, while exact Bayesian inference in code combines them.
The resulting model, VLM-BToM, starts from the pictures that participants saw and predicts ratings on the participants' scales.

## 2. Background

BToM treats social inference as the inversion of a generative model in which agents act approximately rationally given their desires and beliefs [Baker et al. 2009; Baker et al. 2017].
Later models infer what an agent knows from minimal choices and costly information seeking [Aboody and Jara-Ettinger 2020; Aboody et al. 2021].
Others infer whether one agent helps or hinders another [Ullman et al. 2009; Wu et al. 2023].
The five benchmarks of section 5 come from Baker et al. 2017, the two Aboody papers and Wu et al. 2023.
The hand-crafted models of these papers are the original models used for comparison.
Language models and VLMs answer ToM questions without task-specific engineering.
Their answers can break under small changes to a task and often depart from human judgments [Ullman 2023; Schulze Buschoff et al. 2025].
AutoToM lets a language model propose the variables of the agent model and estimate likelihoods, but it reads text descriptions of scenes [Zhang et al. 2025].
BIP-ALM, the method of MMToM-QA, turns video and text into one symbolic state before a language model scores likelihoods [Jin et al. 2024].
VLM-BToM starts from pictures and keeps several readings of each scene instead of one.
Value-guided construal holds that people plan over simplified representations that keep what matters for their choices [Ho et al. 2022].
VLM-BToM applies this idea to perception: the VLM designs the formats for each trial, and `decision_formats` asks it to record the facts that bear on the agent's choices.

## 3. The VLM-BToM model

For each trial, the VLM designs a set of formats $\mathcal{F}$ and fills each format $f$ in $K = 3$ times.
Each filled format is a reading $z_{f,k} = (e_{f,k}, a_{f,k})$, which separates the environment before the action from the observed action.
Once per task, the VLM proposes the variables of a discrete state space $\mathcal{M}$, a prior $P_{\text{VLM}}(m)$ and a score $s_j(m)$ for each question $j$.
For each reading, it writes the action likelihood $P_{\text{VLM}}(a \mid m, e)$ of every state, and code computes

$$
P(m \mid z) \propto P_{\text{VLM}}(a \mid m, e)^{\gamma}\, P_{\text{VLM}}(m), \qquad
P(m \mid x) \approx \sum_{f} \pi_f \sum_{k} \tilde{w}_{f,k}\, P(m \mid z_{f,k}), \qquad
\hat{y}_j = \sum_{m} P(m \mid x)\, s_j(m).
$$

In the default configuration, the likelihood temperature γ is 1, and the format weights $\pi_f$ and the reading weights $\tilde{w}_{f,k}$ are equal.
The code calls this configuration the main model.
Components 0 to 3 run once per trial on the pictures.
Components 4 and 5 run once per task on the instructions and questions alone.
The two branches meet at likelihood evaluation, which sees the text of a reading and never the pictures.
The table gives the final form of each component, as in pipeline v2.
The [pipeline page](../website/code/pipeline.md) has a flowchart, and the [overview](../website/code/overview.md) lists every request setting.

| Component | What the VLM does | What code does |
| --- | --- | --- |
| 0 · Format design | One request per trial and format: positions, grid, scene graph, predicates and everything. It sees the instruction text, every frame in order (and the question picture in Baker), the pictures' pixel size and the questions with their scale labels. It designs a blank format: objects with recognition cues, up to 12 entries (30 for everything) and a coordinate frame where the format needs one. The four selective formats record each agent's observed actions and what the questions depend on; everything records enough to reconstruct what each agent did. | Checks the structure. Removes entries that use words from the rating scales, entries computed from other entries and definitions that list values. Sends every fault back for correction, up to three attempts, and keeps the attempt with the most surviving action entries. A format needs at least one entry for an observed action. |
| 1 · Reading | Fills each format three times from the instruction text, the pictures and the format, with seeds 0, 1 and 2. | Up to 15 readings per trial. |
| 2 · Rule check | Nothing. | Checks types, ranges, the coordinate frame and the length of each series recorded per picture. A value that breaks them becomes undetermined, with one correction request. Keeps the reply with the fewest undetermined values, drops a reading with no observed value and writes each surviving reading as text. |
| 3 · Reading weights | Nothing in the default configuration. | Gives the surviving readings of a format equal weights. Ablations replace these weights. |
| 4 · States and state scores | Once per task, from the instructions and questions only. Lists the variables of the agent's mental state and the levels of each. Then writes each level's answer on each question's scale, in three runs. | Checks for 1 to 4 variables with 2 to 10 levels each and enumerates every combination of levels as a state, at most 48. Averages the score runs and lists order checks for a person to read. |
| 5 · Priors | Once per task and variable, from the instructions only. Writes each level's share of the experiment's trials as whole percentages adding up to 100, in three runs. | Checks and averages the runs, then multiplies the levels' probabilities into a prior over states and normalizes it. |
| 6 · Likelihood evaluation | Once per reading, text only: the instructions, the reading and all states in a shuffled order. Writes what the agent did and what it could have done instead, then for each state a percent from 1 to 99 that an agent in that state acts as described. | Checks that every state has one valid percent and asks again up to three times. Leaves out a reading in which the VLM finds no behaviour. |
| 7 · Inference | Nothing. | Computes each reading's posterior by Bayes' rule with γ = 1 and averages the readings of a format with equal weights. |
| 8 · Rating | Nothing. | Averages the five formats' posteriors with equal weights and predicts each rating as the expected state score. Normalizes the Baker belief ratings to sum to one. Predicts from the prior when a trial has no usable reading. |

In the main setting every VLM request thinks before it answers.
Qwen3.8 thinks with a budget of 16,000 tokens and Qwen's sampling parameters for thinking: temperature 1.0, top_p 0.95, top_k 20, min_p 0 and presence_penalty 0.
Qwen4 thinks at the effort level "high" with no budget, with the same prompts and sampling parameters.
The switch `VLM_THINKING` turns thinking on or off for every request at once.

**The `decision_formats` extension.** It adds one paragraph to the prompt of format design and one sentence to the prompt of reading.
Both texts are the same for every task and format, and they use no ground truth.
The paragraph asks every format to also record the facts that bear on each agent's choices.
The first kind of fact is the options an agent had where it chose and what each would cost, such as distances, steps and detours.
The second is what an action changed for another agent or for the goal, such as whether a route is now blocked and how its length changed.
The third is what the agent could and could not see from where it stood.
The prompt says that these entries record observable consequences and costs, not mental states.
The added sentence asks the reading to work these facts out by counting cells and steps and by checking lines of sight.
The runs reuse the states and priors saved with the Qwen3.8 batch `c03-main-2026-12-06b`, so only components 0 and 1 change.
The code is [`decision_formats.py`](../src/vlmbtom/ablations_0_3/decision_formats.py), run by `python -m vlmbtom.commands.run_decision_formats`.

## 4. Research questions

- **RQ1.** How well does VLM-BToM align with human judgments, and does it improve with a more capable VLM?
  VLM-BToM is compared with direct querying on both backbones, with thinking on and off, and with a fitted likelihood temperature.
- **RQ2.** How do format design, mixing formats, and choice-relevant construals decide alignment?
  Each single format is compared with the mix of all five, and the default formats with `decision_formats`.
- **RQ3.** How much error comes from visual perception versus downstream cognitive components?
  Hand-filled ground-truth readings, reweighting by render and compare, and the ablations of components 4 to 7 address it.
- **RQ4.** What causes the largest deviations from human judgments, and what explains the gap to human-level intelligence?
  The largest gap on each of four benchmarks is traced to a stage of the pipeline.
  The model is also compared with human split-half reliability.

## 5. Benchmarks

VLM-BToM is evaluated on five classic visual ToM benchmarks with 158 trials and 560 human-rated items in total.
An item is one question about one trial, and its human value is the mean rating over participants.
Every run uses all trials of each task, with no fixed split into development and held-out trials.
The fitted temperature γ holds out each trial in turn.

| Benchmark | Source | Task code | Trials | Pictures per trial | Raters per trial | Question and scale |
| --- | --- | --- | --- | --- | --- | --- |
| Aboody Egg Hunt | Aboody et al. 2021 | `aboody1` | 19 | 1 | 40 | How much the agent knows about the prize in each of two fields, 0–100 |
| Aboody Pirates | Aboody and Jara-Ettinger 2020 | `aboody2` | 18 | 1 | 40 | How much the pirates know about the treasure, and how informative they think the map is, 0–100 |
| Wu 1 | Wu et al. 2023, experiment 1 | `wu1` | 24 | 9–12 frames | 50 | Whether Blue intends to help or hinder Red, 0–100 |
| Wu 2 | Wu et al. 2023, experiment 2 | `wu2` | 24 | 15–22 frames | 50 | The same question for interactions that need recursive reasoning, 0–100 |
| Baker Food Trucks | Baker et al. 2017, experiment 1 | `baker1` | 73 | 2–33 frames and a question picture | 16 | Desire for each of three trucks on a 1–7 scale, and the initial belief about what occupies a hidden parking spot, normalized to probabilities |

The items fall into six evaluation scopes.
A scope is a set of items scored together.
Questions on different scales are never pooled, so Baker desires and Baker beliefs are separate scopes.

| Scope | Items | Original model r | Human split-half r, corrected | Mean absolute error of the constant midpoint |
| --- | --- | --- | --- | --- |
| Egg Hunt | 38 | 0.94 | 0.95 | 12.2 |
| Pirates | 36 | 0.86 | 0.99 | 24.2 |
| Wu 1 | 24 | 0.97 | 1.00 | 38.0 |
| Wu 2 | 24 | 0.72 | 0.99 | 24.9 |
| Baker desires | 219 | 0.91 | 0.96 | 1.13 |
| Baker beliefs | 219 | 0.78 | 0.91 | 0.068 |

The Wu animations, data and original model come from the authors' public repository.
The Aboody pictures and individual ratings come from CogGym, aligned with the authors' OSF data.
The project draws the Baker stimuli from the maps, paths and sprites in the authors' repository.
Baker scenarios 11, 12, 22, 71 and 72 are left out, as in the original analysis.
Instruction screens are chosen by CogGym's rule.
Parts of the model get the instruction text without its pictures, while direct querying gets the pictures too.
[Tasks and data](../website/code/tasks.md) lists every difference from the participants' materials.
Baker experiment 2 is not part of VLM-BToM, because its questions ask about the state of the world rather than an agent's mental state.

## 6. Comparison points and metrics

**Direct querying.** The VLM sees the instructions with their pictures, every frame of the trial and the questions in the wording participants saw, and writes a rating for every question.
The report averages three asks per trial for Qwen3.8 and two for Qwen4, with the same thinking setting as VLM-BToM.
It also shows three other Qwen3.8 settings: written ratings without thinking, and letter probabilities with and without thinking.
Section 8 describes the two implementations of direct querying.

**Constant midpoint.** This predictor answers every question with the midpoint of its scale, or 1/n for each of the n options of a distribution.
Its MAE serves as a floor.

**Original models.** These are the hand-crafted models of the source papers, with the correlations each paper reports.
Their mean r over the six scopes is 0.86.
The papers report in different ways, such as bootstrap cross-validation in Baker et al. 2017, so this comparison is approximate.

**Human split-half reliability.** Participants are split into two halves 1,000 times.
The correlation between the halves' item means is corrected to the full sample with the Spearman–Brown formula.
It averages 0.97 over the six scopes and serves as a ceiling.

**Metrics.** The main metric is the Pearson correlation r between predictions and human item means within each scope.
The second is the mean absolute error (MAE) on the scope's own scale, with Baker beliefs as probabilities.
The scale-normalized MAE divides it by the scope's rating range: 100 for the 0–100 scales, 6 for desires and 1 for beliefs.
Means over the six scopes are plain averages.
Intervals come from 10,000 bootstrap resamples of whole trials.
A difference between two rows is computed on the same resamples and counts as significant when its 95% interval excludes zero.
[Scoring](../website/code/scoring.md) gives the details, including R² and the r within Wu trials where Red fails or succeeds.

## 7. Ablations

Each ablation changes one part of the default configuration and compares the result with it.
[ablations.md](ablations.md) gives the designs and results.

- **Components 0 to 3.** Single formats are compared with the mix of five, and `decision_formats` changes the prompts of components 0 and 1.
  Other rows choose or weight the formats by a value score $V(R) = \log P(a \mid R) - \lambda C(R)$, or by how closely their ratings agree with those of everything.
  Further rows replace the equal reading weights with weights from an extended rule check in which the VLM writes each trial's physical rules, from picture agreement, from a whole-reading match, from the behaviour a reading explains, or from render and compare.
  Picture agreement and the whole-reading match ask the VLM whether a reading agrees with the pictures, claim by claim or as a whole.
  Render and compare draws the scene a reading describes and compares the drawing with the real pictures.
  Hand-filled ground-truth readings on a 30-trial subset replace the VLM's readings.
  See [reading weights](../website/code/reading-weights.md) and [render and compare](../website/code/render-and-compare.md).
- **Components 4 to 7.** The VLM's states are compared with the original papers' states, its priors with uniform priors, and exact Bayes in code with a posterior written by the VLM.
  The likelihood ablation starts from the original model on ground-truth readings and replaces the planner's likelihood with the VLM's, on Wu and Baker.
  Thinking on against thinking off counts as one more ablation of the whole model.
- **No new requests.** One row fits a single likelihood temperature γ on held-out data: each trial takes the γ from {1, 2, 4, 8, 16} with the lowest MAE on the other trials of its task.
  Another treats readings without behaviour as showing the prior.
- **Other likelihoods.** On the v1 run without thinking, three other likelihoods replace component 6: a yes or no question per state, five named levels with thinking, and the default likelihood with thinking for component 6 alone.

## 8. Pipeline versions and implementations

### Two pipeline versions

Two versions of the pipeline produced the results.
They share the design of section 3 and differ in components 0 to 2 and in the VLM client.

| Version | Code | Status |
| --- | --- | --- |
| v1 | Tag `v1` | Earlier code of components 0 to 2 and the client; components 3 to 8 work as in v2. |
| v2 | Tag `v2`, the current code in `src/vlmbtom/` | Final form, described in section 3. |

### What changed from v1 to v2

In format design, component 0:

- The four selective formats are asked to record each agent's observed actions and what the questions depend on, and to leave out the rest.
  In v1 all five formats were asked to allow a reconstruction of what each agent did, and the selective ones to select what matters for the question.
- The prompt states the pictures' pixel size.
- Scene graphs and predicates may hold relation items, `[subject, relation, object]`.
- A definition that lists coordinate values is a fault sent back for correction.
- Every fault of a reply other than the last attempt goes back for correction.
  A fault of the frame no longer hides faults of the entries.
- The kept attempt has the most surviving action entries, where v1 kept the one with the fewest removed items.
- The reply limit is 131,072 tokens, the service's maximum, where v1 used 12,000.

In reading and the rule check, components 1 and 2:

- The reply limit is 131,072 tokens, where v1 scaled it with the size of the template from a minimum of 3,000.
- A series recorded per picture with the wrong number of items becomes undetermined after one correction.
- Of the replies with an observed value, the one with the fewest undetermined values is kept, where v1 kept the latest one.

In the client:

- Every request is asked at a named position of a named run.
- The reply cache answers only a resumed run with the same run name, position and request, where the v1 cache answered any identical request.

Components 4 to 8 send the same request bodies in both versions, with the same seeds and thinking budgets.
The v2 batch asked components 4 and 5 again, so its states differ from those of the v1 runs.
For example, Wu 1 has 2 states in the v2 batch and 18 in the v1 run with thinking.
The commit messages between the two versions list every change.

### Which result comes from which version

| Result | Backbone | Code | Where the report uses it |
| --- | --- | --- | --- |
| Full run without thinking, 2026-12-02, with its other likelihoods and fitted γ | Qwen3.8 | v1 | RQ1, thinking off |
| Full run with thinking, started 2026-12-03 | Qwen3.8 | v1 | RQ1, the mean of 0.83; the base of Table A1 |
| Ablations of components 4 to 7, including thinking on against off | Qwen3.8 | v1 | RQ3, Table A1 |
| VLM-BToM with Qwen4 | Qwen4 | v1, through `scripts/qwen4max_full.py` | RQ1, Figures 3 and A2 |
| Direct querying, four settings | Qwen3.8 | `src/baselines/yybbbb/` as at v1 | Figures 3 and A2 |
| Direct querying, written ratings | Qwen4 | `src/baselines/yybbbb/` as at v1 | Figures 3 and A2 |
| Thinking batch `c03-main-2026-12-06b`, with its rows for single formats | Qwen3.8 | v2 | RQ1 and RQ2, Figures 3, 4a, A1 and A2 |
| γ fitted on that batch | Qwen3.8 | v2 | RQ1, Figure A2 |
| `decision_formats`, two samples | Qwen3.8 | v2 | RQ2, Figures 2, 3 and 4a |
| Hand-filled readings and the spread of single readings, on 30 trials | Qwen3.8 | v2, batch `c03-main-2026-12-06b` | RQ3, Figures 4b and 4c |
| Render and compare, and the other ablations of components 0 to 3 | Qwen3.8 | v2, run to be confirmed | RQ3 |
| Failure traces | Qwen3.8 | to be confirmed | RQ4, Figure 5 |
| B1 to B4 of `src/baselines/cocomao/` | Qwen3.8 | standalone scripts | not used |

The ablations of components 0 to 3 reuse the saved inference of a v2 run.
The code of the hand-filled readings names batch `c03-main-2026-12-06b`.
The code of the other ablations does not record which saved run they used, so that run is to be confirmed.
The Qwen4 runs left `src/vlmbtom/` unchanged.
Wrapper scripts changed the model and the request parameters.
Qwen4 counts thinking inside `max_tokens`, so the wrapper raises every `max_tokens` by 131,072.
The drivers in `scripts/` now run on the v2 code, so running them on v1 needs the tag `v1`.

Three cautions follow from the table.
First, the report's Qwen3.8 numbers for VLM-BToM come from v2 and its Qwen4 numbers from v1.
The rise in mean r from 0.84 on Qwen3.8 to 0.89 on Qwen4 therefore combines a change of backbone with a change of pipeline version.
On v1, the Qwen3.8 run with thinking has a mean r of 0.83.
The backbone comparison also includes the thinking setting, a budget of 16,000 for Qwen3.8 against effort "high" with no budget for Qwen4.
Second, the ablations of components 4 to 7 are differences within v1, measured against the v1 run with thinking.
Third, the service does not return the same reply to the same request, even with the same seed.
A rerun under a new run name is a new sample.
Only the local reply cache repeats a run exactly.
`decision_formats` was run twice.
None of the 785 formats present in both of its samples is the same in both.
Its two samples give Wu 2 an r of 0.822 and 0.879.

The `decision_formats` runs include two fixes that the reported batch lacks.
When a reading repeats the format instead of filling the template, the correction names this fault and attaches the template.
An extra `item_kind` field on an entry of a single kind is removed first, so it no longer drops the entry's choices or coordinates.
The batch they are compared with asks its readings that repeated the format again with the first fix.
This changes the batch's r by at most 0.003.

### Direct querying: two implementations

Two implementations ask Qwen3.8 the same four settings.

| Setting | Thinking | Rating | `yybbbb` name | `cocomao` name |
| --- | --- | --- | --- | --- |
| Written, no thinking | off | A whole number written on the participants' scale | `written_nothink` | B1 |
| Letters, no thinking | off | The probability of the high end, read from the answer letter, in both letter orders | `logits_nothink` | B2 |
| Letters, thinking | on | As above, read after the model's reasoning | `logits_think` | B3 |
| Written, thinking | on | A whole number written on the participants' scale | `written_think` | B4 |

| | `src/baselines/yybbbb/` | `src/baselines/cocomao/` |
| --- | --- | --- |
| How it runs | Inside the project, with its task data, client and scoring code | Standalone scripts that save one row per sample in CSV files |
| Samples | 3 written asks per trial; one letter read per letter order | 20 per target on Wu and Aboody, 3 on Baker |
| Thinking budget | 16,000 | 16,000 at the medium level and 1,024 at the low level |
| Tasks | The five benchmarks | The five benchmarks and Baker experiment 2 |
| Other backbone | Qwen4, written ratings, 2 asks per trial, effort "high" | None |
| In the report | Every number for direct querying, for both backbones | Not used |

The `yybbbb` package was written at v1 in `src/baselines/qwen3_8_flash/` and `src/baselines/qwen4_max/`.
It has since moved to `src/baselines/yybbbb/` and now asks its requests at named positions, as the v2 client requires.
The two implementations give different ratings on some items, so a number for direct querying should name its implementation.
Each folder's README describes its runs and outputs.
`run_task --send-baseline-requests` also offers an older form of direct querying that reads letter probabilities without thinking.
No result in the report uses it.

## References

- Aboody, R. and Jara-Ettinger, J. 2020. From information-seeking actions (and their costs), adults jointly infer both what others know, and what they believe they can learn. Proceedings of the Annual Meeting of the Cognitive Science Society.
- Aboody, R., Davis, I., Dunham, Y. and Jara-Ettinger, J. 2021. I can tell you know a lot, although I'm not sure what: Modeling broad epistemic inference from minimal action. Proceedings of the Annual Meeting of the Cognitive Science Society.
- Baker, C. L., Saxe, R. and Tenenbaum, J. B. 2009. Action understanding as inverse planning. Cognition.
- Baker, C. L., Jara-Ettinger, J., Saxe, R. and Tenenbaum, J. B. 2017. Rational quantitative attribution of beliefs, desires and percepts in human mentalizing. Nature Human Behaviour.
- Ho, M. K., Abel, D., Correa, C. G., Littman, M. L., Cohen, J. D. and Griffiths, T. L. 2022. People construct simplified mental representations to plan. Nature.
- Jin, C. et al. 2024. MMToM-QA: Multimodal theory of mind question answering. Proceedings of ACL.
- Schulze Buschoff, L. M., Akata, E., Bethge, M. and Schulz, E. 2025. Visual cognition in multimodal large language models. Nature Machine Intelligence.
- Ullman, T. 2023. Large language models fail on trivial alterations to theory-of-mind tasks. arXiv:2302.08399.
- Ullman, T., Baker, C., Macindoe, O., Evans, O., Goodman, N. and Tenenbaum, J. B. 2009. Help or hinder: Bayesian models of social goal inference. Advances in Neural Information Processing Systems.
- Wu, S. A., Sridhar, S. and Gerstenberg, T. 2023. A computational model of responsibility judgments from counterfactual simulations and intention inferences. Proceedings of the Annual Meeting of the Cognitive Science Society.
- Zhang, Z., Jin, C., Jia, M. Y., Zhang, S. and Shu, T. 2025. AutoToM: Scaling model-based mental inference via automated agent modeling. Advances in Neural Information Processing Systems.
