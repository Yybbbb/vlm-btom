# VLM-BToM Proposal 存档（提交版 + 老师反馈 + 完整英文版）

最后更新：2026-11-18

本文件存档 CogAI final project proposal 的三部分内容：

1. 提交到表单的文本（截止 2026-11-08）
2. 老师的反馈，以及我们的回复草稿
3. 完整的英文 proposal（在线版：https://claude.ai/artifact/8TvWMEbKDgBWNPA4U8fYLd）

注意：英文完整版写于老师反馈之前，没有包含"⓪ 表示选择"这个新组件。最新计划以《VLM-BToM 项目说明（组内版）》为准。

---

## 1. 提交版（Google 表单）

这是我们为表单准备的文本，实际提交内容以表单记录为准。

**Project title**

VLM-BToM: Letting a Vision-Language Model Fill In the Parts of Bayesian Theory of Mind

**Team members**

三人全名（见表单）。

**Description of the project**

Problem. People are good at reading minds from behavior. If we watch someone walk past one food truck, peek around a corner, and then come back, we can guess what they wanted and what they expected to find. Bayesian theory of mind models capture these judgments well, but they only run on hand-coded scenes, and every piece is written by hand for one task. Vision-language models can look at the actual images, but they answer directly, and their answers often don't match what people say. Recent work has let language models fill in the parts of a Bayesian ToM model, but only from text.

Model. We want to bring the two together. In VLM-BToM, a vision-language model reads the scene (where things are and what the agent did), suggests what the agent might want or believe, says how plausible each guess is to begin with, and judges how likely the observed actions are under each guess. The Bayesian inference itself stays as real computation in code. Because the model can misread a scene, we keep several readings, weight each by how well a re-rendered version matches the image, and average over them. We'll compare against asking the model directly, against the original hand-built models, and against a version given the true scene, and we'll swap components one at a time to see which ones can be handed over. We expect the Bayesian version to track people more closely, with the action likelihood being the hardest part to hand over.

Data. No new data collection is needed. We use six published experiments that share individual human ratings, true scene layouts and the original models' predictions: Baker and colleagues' food-truck and cart studies, Aboody and colleagues' egg-hunt and pirate studies (also in CogGym), and Wu and colleagues' helping-vs-hindering animations. We'll measure fit to average ratings, fit to the spread of individual ratings, and how close we get to human split-half reliability.

Relation to the course. The project directly tests the model-based vs. model-free theory of mind contrast from class, with rational agent models (MDPs and POMDPs with softmax choice) as the backbone. It builds on the later lectures on putting foundation models inside Bayesian inference, treats the scene readings as proposals in importance sampling, and uses analysis by synthesis to weight them.

**Expected outcome**

勾选：Novel models。

---

## 2. 老师的反馈与我们的回复

### 老师的反馈（原文）

> The scenarios you consider might be too simple for VLM. Currently it seems that you are using VLMs for perception. If perception is clear, then it will be essentially the same as using the ground-truth state. However, (and maybe you are already considering this), figuring out the type of representation (e.g., continuous location, scene graph, predicates, etc.) necessary for the given ToM problem, with proposals from VLMs, could be an interesting problem. As long as you are not just treating VLMs as a perception model, it would be fine. A related work could be this: https://codec-lab.github.io/papers/ho2022people.pdf People use come up with representations that simply planning. Here, it could be for inverse planning.

相关论文：Ho, Abel, Correa, Littman, Cohen & Griffiths (2022). People construct simplified mental representations to plan. *Nature* 606. 核心思想是"按价值构建表示"（value-guided construal）：人在规划时只把部分因果关系（如迷宫里的部分障碍物）放进表示里，选择使"用该表示规划出的方案在真实任务中的效果"减去"表示的复杂度成本"最大的那个。

### 我们的回复（草稿）

> Hi Professor Shu,
>
> Thank you for the feedback and for the pointer to Ho et al. (2022). It's very helpful.
>
> We agree that using the VLM only for perception is too close to using the ground-truth state. We plan to have the VLM supply as many parts of the ToM model as possible: candidate mental states and their priors, action likelihoods, and, following your suggestion, the representation the inverse planning problem needs (e.g., locations, scene graphs, or predicates), chosen in the spirit of value-guided construal.
>
> Thanks again,
> [Your names]

### 由此带来的调整（详见组内版）

- 新增组件 ⓪ 表示选择：VLM 提出候选表示（连续位置、网格、场景图、谓词，以及放进哪些物体和关系），按 V(R) = log P(a | R) − λ·C(R) 打分选择。
- 研究问题新增第 3 问：VLM 能否为具体的 ToM 问题提出合适的表示，和原论文手写的表示相比如何。
- 加入无关物体的更难场景变体，用"心理状态已知"的生成数据测准确率和校准。
- 待组内讨论：消融 3 是否换成"VLM 选的表示 vs 原论文的表示"。

---

## 3. 完整英文版 proposal

# VLM-BToM: Letting a Vision-Language Model Fill In the Parts of Bayesian Theory of Mind

### Problem

People infer what others want, believe, know and intend from a glance at their behavior. Bayesian Theory of Mind (BToM) matches these judgments closely (r ≈ 0.9; Baker et al., 2017), but every component, from the scene description to the agent's planner, is hand-written for a single task. Vision-language models (VLMs) read raw images but answer end-to-end, a model-free mapping that often diverges from human judgments (Schulze Buschoff et al., 2025). AutoToM (Zhang et al., 2025) lets a language model supply the components of a Bayesian ToM model, but it takes text as input. BIP-ALM (Jin et al., 2024) handles video but commits to a single perceptual parse.

**Research question:** if a VLM supplies every component of a Bayesian ToM model except the inference itself (scene parses, candidate mental states, their priors and action likelihoods), do the resulting inferences from images match human judgments better than the VLM's own answers? And which components can a VLM supply without losing human-likeness?

### Proposed model: VLM-BToM

VLM-BToM lets a VLM supply four components of a Bayesian agent model and computes Bayes' rule over them in code. It keeps several weighted readings of the scene instead of trusting one.

(Figure: stimulus x → VLM proposes K scene parses → each parse zₖ gets weight wₖ from render-and-compare → Bayesian agent model, with VLM-supplied m and P(m), VLM-supplied P(a | m, z), and Bayes' rule in code → weighted average Σ wₖ P(m | zₖ), mapped to a rating per item.)

Each VLM reading is weighted by how well it re-renders the image. For each reading, Bayes' rule combines the VLM's hypotheses, priors and likelihoods, and the results are averaged by weight.

1. **Scene parses (VLM).** The VLM samples K structured readings z = (e, a) of the stimulus in a task-specific JSON schema: the environment e (walls, objects, their identities and positions) and the agent's actions a.
2. **Parse weights (not VLM).** Validity rules set the prior p(z), for example no path through a wall. Each parse is re-rendered and compared with the image to give the likelihood p(x | z).
3. **Mental-state hypotheses and priors (VLM).** Given a parse and the question, the VLM proposes candidate mental states m and a prior P(m) over them, such as truck preferences and beliefs about the hidden spot, levels of knowledge, or helping vs. hindering.
4. **Action likelihood (VLM).** The VLM scores how likely an agent with mental state m is to produce the observed actions, P(a | m, e). We read token log-probabilities from an open-weights VLM and score whole trajectories or key steps, not every step.
5. **Inference (code, not VLM).** Bayes' rule gives P(m | z) for each parse; the parses are averaged by weight, and the posterior is mapped to each task's rating scale.

```latex
P(m \mid x) \approx \sum_{k=1}^{K} \tilde{w}_k \, P(m \mid z_k), \qquad z_k \sim q_{\text{VLM}}(z \mid x), \quad \tilde{w}_k \propto p(x \mid z_k)\, p(z_k), \quad P(m \mid z) \propto P(a \mid m, e)\, P(m)
```

The VLM and the prompt templates stay fixed across tasks; only the question and the JSON schema change. The original hand-written models (Baker's BToM, Aboody's and Wu's models) provide reference versions of components 3 and 4 for comparison.

### Data

We use six published experiments from three studies whose human data are public, so no new participants are needed. Each one also ships the ground-truth scene structure and the original model's predictions.

| Experiment | Human judgment (scale) | Individual human data | Ground truth and original model |
| --- | --- | --- | --- |
| [Baker et al. 2017](https://github.com/clbaker/BToM), Exp. 1: food trucks | Desire for each truck and prior belief about the hidden spot (1–7) | 16 people × 73 scenarios | Maps, agent paths; BToM predictions |
| Baker et al. 2017, Exp. 2: what is where | Plausibility of 6 cart configurations (0–10) | 176 people × 19 scenarios | Scenario files, solved POMDP policies; BToM predictions |
| [Aboody et al.](https://osf.io/pjy6x/?view_only=29179474c925486098ea914ba5049467), Exp. 1: egg hunt | How much the agent knows about each field (0–100) | 40 people × 19 trials | Egg coordinates, chosen field; Python model and predictions |
| Aboody et al., Exp. 2: pirates and maps | Pirate knowledge and map informativeness (0–100) | 40 people × 18 trials | Island size, map cost, choice; Python model and predictions |
| [Wu, Sridhar & Gerstenberg 2023](https://github.com/cicl-stanford/counterfactual_agents), Exp. 1: helping or hindering | Whether one agent intended to help or hinder another (0–100) | 50 people × 24 animations | Grid maps; Python model and predictions |
| Wu et al. 2023, Exp. 2: interactions needing recursive reasoning | Same intention judgment (0–100) | 50 people × 24 animations | Grid maps; Python model and predictions |

The Aboody images and per-person ratings come from [CogGym](https://github.com/lance-ying/coggym). Wu's stimuli are animated GIFs with still frames, and its code and data are MIT-licensed. We render the Baker stimuli as images from the stored maps, paths and sprites. In a preliminary check, split-half human reliability (Spearman–Brown corrected) is 0.96 for desire and 0.84 for belief in Baker Exp. 1, 0.99 in Baker Exp. 2, 0.95 and 0.99 for Aboody, and 0.997 and 0.99 for Wu.

### Expected outcomes

- **H1.** VLM-BToM fits human judgments better than VLM-only in R² and distributional fit in all six experiments. That result would show the Bayesian structure helps even when a VLM supplies its parts.
- **H2.** Handing scene parsing, hypotheses and priors to the VLM costs little, and handing over the action likelihood costs the most. The loss should be largest in Baker's tasks, where inferences hinge on small differences in path efficiency, and smallest in Wu's two-hypothesis task.
- **H3.** Multiple weighted parses beat a single parse, most on perceptually ambiguous scenes such as tightly clustered eggs.

Deliverables: an open pipeline, re-rendered Baker stimuli, evaluation code with distribution and ceiling metrics, and a 4–8 page paper. A negative result is still informative, because the component swaps show which part of the model is the bottleneck.

**How we will test it.** Every condition answers the same items. The conditions form a ladder from fully hand-written to fully VLM-supplied, so each step shows the cost of handing one part of the model to the VLM.

| Condition | Scene parses | Hypotheses, priors, likelihood | Inference | Role |
| --- | --- | --- | --- | --- |
| Random | none | none | uniform answer | Floor |
| VLM-only (direct rating, verbalized distribution, chain of thought) | VLM | VLM | VLM | Main baseline |
| **VLM-BToM (ours)** | VLM, K weighted | VLM | Bayes' rule | Proposed model |
| Ground truth + VLM components | Ground truth | VLM | Bayes' rule | Isolates perception; closest to AutoToM's text setting |
| Original model | Ground truth | Hand-written | Bayes' rule | Fully hand-written reference |
| Human split-half | none | none | none | Noise ceiling |

**Metrics.** R² between model predictions and human item means, following the CogGym protocol; Jensen–Shannon divergence between the model's predicted distribution and the distribution of individual human ratings; and each score as a percentage of the human ceiling. Components that need probabilities use an open-weights VLM (e.g., Qwen2.5-VL) whose token log-probabilities are accessible, and we repeat key conditions with a second VLM. The reference models keep their published parameters (β, τ), or set them by cross-validation on Baker's published folds.

**Ablations.**

1. **Scene parses, single vs. multiple:** the top-1 parse against K weighted parses. This tests whether carrying perceptual uncertainty into inference matters.
2. **Action likelihood, VLM vs. hand-written planner,** with every other component still from the VLM. This tests whether a VLM can replace the planner, the component that does most of the inferential work.
3. **Hypotheses and priors, VLM vs. the original enumeration and priors.** This tests whether a VLM sets up the hypothesis space without missing hypotheses that people consider.

### Relation to course topics

The project tests Lecture 2's claim that model-based ToM generalizes where model-free ToM does not, with a VLM as the model-free baseline. It follows Lectures 14–15 in putting foundation models inside Bayesian inference rather than in place of it.

| Model component | Course topic | Lecture |
| --- | --- | --- |
| Framing: VLM-only vs. VLM-BToM | Model-free vs. model-based Theory of Mind; level-0 and level-1 agent models | L2 |
| Structure of the agent model | Bayesian cognition (prior, likelihood, posterior); MDP/POMDP agents with softmax rationality and belief updates (Ch. 14 reading); level-1 agents that help or hinder another agent | L2–L4, L13 |
| VLM-supplied hypotheses, priors and action likelihoods | Foundation models proposing hypotheses and supplying the terms of Bayesian inference | L14–L15 |
| Scene parses as proposals | Neural networks as data-driven proposals, e.g., 3DP3 initialized by DenseFusion; amortized inference | L13–L14 |
| Render-and-compare weights | Vision as inverse graphics; analysis by synthesis. Unlike VIGA, we keep posterior uncertainty over scenes | L6, L14 |
| Averaging over parses | Importance sampling with weighted particles | L9, L12 |
| Inference in the reference models | Exact enumeration (Baker); rejection sampling (Aboody) | L8, L9 |
| Optional: frame-by-frame parsing of trajectories | Sequential Monte Carlo | L11–L12 |
