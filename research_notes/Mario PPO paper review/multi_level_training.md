# Training one on-policy RL policy on many levels: sampling, curricula, interference, forgetting, distillation

Scope note for the report writer: the project context is one PPO network from pixels (Nature-CNN, 4x84x84, 7 actions) that should pass as many Super Mario Bros levels as possible in at most 10M cumulative agent steps. Each level is evaluated over 20 sampled-action episodes and passes at flag rate >= 0.8. The current method allocates steps across levels in proportion to recent failure rate, with a 3% floor and a 30-35% cap. Mario has a small, fixed set of hand-made levels. It is not a procedural generator, so methods that need a level generator (PAIRED, ACCEL) transfer only partly.

Verification status. "(abstract verified)" means I read the arXiv abstract page in this pass. "(full text verified)" means I read the paper text itself. Claims marked "(from paper, not re-verified this pass)" come from my prior knowledge of the paper. They are cited to the canonical arXiv page, and the report writer should treat their exact numbers with care.

---

## 1. Level/task sampling and curricula (PLR, learning progress, UED, success-rate vs TD scores, and theory of step allocation)

### Takeaway
Adaptive level sampling reliably beats uniform sampling. The scores with the strongest evidence target the learning frontier:
- **TD-error/GAE-magnitude (PLR):** score levels by the size of their recent value errors.
- **Learnability p(1-p):** a success-rate score that is highest for levels solved about half the time (SFL).
- **Learning progress:** the change in success rate over time (TSCL, Kanitscheider).

Prioritising pure failure rate (1-p) is the scheme closest to the team's, and it is the weakest of these. It pours samples into unsolvable tasks: SFL reports that an oracle 1-p score "performs poorly" unless restricted to solvable levels. The team's 30-35% cap is an ad-hoc guard against exactly this. No paper found compares "allocate by failure rate with floor and cap" head-to-head with PLR or learning progress on a small fixed set of levels. The theory of optimal allocation is mostly bandit framings plus simple sample-count arguments, not tight guarantees.

### Cited Findings

**Prioritized Level Replay (PLR) and its descendants**
- PLR (Jiang, Grefenstette, Rocktaschel; ICML 2021) replays previously seen levels in proportion to a score estimating "future learning potential", computed from TD errors. It "significantly improves sample efficiency and generalization on Procgen Benchmark". Combined with the previous best method (UCB-DrAC), it gives "over 76% improvement in test return relative to standard RL baselines" (abstract verified) — [arXiv 2010.03934](https://arxiv.org/abs/2010.03934); venue: [PMLR v139](https://proceedings.mlr.press/v139/jiang21b.html)
- PLR details (from paper, not re-verified this pass) — [arXiv 2010.03934](https://arxiv.org/abs/2010.03934):
  - Scoring functions compared: policy entropy, least-confidence, margin, one-step TD error, and the average magnitude of the GAE ("L1 value loss"). The L1 value loss with rank-based prioritisation was best.
  - The sampling distribution mixes the score with a staleness term, so a level not visited recently gets re-scored. Defaults are temperature beta=0.1 and staleness mixing rho=0.1.
  - Experiments use the Procgen "easy" protocol: 200 training levels and 25M steps per game, with Procgen's PPO defaults.
- Robust PLR / "Replay-Guided Adversarial Environment Design" (Jiang, Dennis et al., NeurIPS 2021) (from paper, not re-verified this pass) — [arXiv 2110.02439](https://arxiv.org/abs/2110.02439):
  - It shows that taking gradient updates only on replayed (curated) levels, and not on freshly sampled ones, makes PLR a regret-minimising UED method with a minimax-regret guarantee at equilibrium.
  - It replaces the L1 score with "positive value loss".
- ACCEL (Parker-Holder et al., ICML 2022) adds small edits (mutations) to high-regret replayed levels. It reports gains over PLR and PAIRED on mazes and BipedalWalker (from paper, not re-verified this pass) — [arXiv 2203.01302](https://arxiv.org/abs/2203.01302)
- PAIRED (Dennis et al., NeurIPS 2020) trains a level-generating adversary to maximise regret between two agents. It needs a parameterised level generator, which Mario does not have (from paper, not re-verified this pass) — [arXiv 2012.02096](https://arxiv.org/abs/2012.02096)

**Success-rate scores vs TD/regret scores (most relevant to "allocate by failure rate")**
- "No Regrets" (Rutherford et al., 2024) (full text verified) — [arXiv 2408.15099](https://arxiv.org/abs/2408.15099); [HTML v3](https://arxiv.org/html/2408.15099v3):
  - It reports that the practical regret approximations used by PLR and ACCEL "do not correlate with regret but with success rate". As a result, much of training happens on levels the agent has already mastered.
  - Measured buffer statistics: PLR and ACCEL replay buffers averaged learnability of only ~0.01-0.02 and success rates of 0.84-0.97. SFL's buffer averaged learnability 0.22 (the maximum possible is 0.25) and success rate 0.59.
  - SFL (Sampling For Learnability) scores each level by p(1-p), the variance of a Bernoulli success.
  - SFL procedure: every T=50 updates, it samples N=5000 random levels, rolls out the policy, and keeps the top K=1000 by learnability. Each batch then mixes rho=0.5 buffer levels with 0.5 fresh random levels.
  - Results: SFL outperformed DR, PLR and ACCEL on an adversarial CVaR robustness evaluation in Minigrid, single- and multi-agent JaxNav, and XLand-Minigrid. On Minigrid's hand-designed test set, all methods were similar.
- The same paper reports that an oracle "Perfect Regret" score using 1-p "performs poorly" under unrestricted sampling, "due to it prioritising unsolvable levels". It worked only when sampling was restricted to solvable levels (full text verified). This is the closest published evidence on pure failure-rate prioritisation — [arXiv 2408.15099](https://arxiv.org/html/2408.15099v3)

**Learning-progress (LP) curricula**
- Teacher-Student Curriculum Learning (Matiisen et al.) (abstract verified) — [arXiv 1707.00183](https://arxiv.org/abs/1707.00183):
  - The teacher favours subtasks with the steepest slope of the learning curve. It also re-selects subtasks whose performance is declining, to counter forgetting.
  - In Minecraft mazes, it solved a maze that could not be learned directly, and learned "an order of magnitude faster" than uniform subtask sampling.
  - It "matches or surpasses" hand-crafted curricula.
- Kanitscheider et al. (OpenAI, 2021), "Multi-task curriculum learning in a complex, visual, hard-exploration domain: Minecraft" (full text verified) — [arXiv 2106.14876](https://arxiv.org/abs/2106.14876):
  - LP is the difference between a fast and a slow exponential moving average of each task's success probability. "Bidirectional" LP uses the absolute difference, so drops in performance (forgetting) also raise a task's priority.
  - A reweighting function magnifies LP on low-success tasks.
  - The sampler puts 90% of sampling weight on roughly 20% of tasks with the largest reweighted LP. This was "designed to strike a balance" between focusing only on top-LP tasks, "which can cause catastrophic forgetting of all other tasks", and uniform sampling, which wastes compute.
  - Unidirectional LP (increases only) "undergoes cycles where it forgets and rediscovers a large fraction of discovered items". Bidirectional LP prevented this.
  - Uniform sampling "flatlines at a low level": a uniform-only baseline obtained only 17 items with success probability > 0.05. Bidirectional LP discovered the most items of all treatments, a superset of the items found by the others. I did not extract its exact item count.
  - Caveats: one run per treatment ("21d on 32 GPUs"), though the authors state inter-run variation was low. Pixels plus an LSTM, at a scale far above 10M steps.
- ALP-GMM (Portelas et al., CoRL 2019) fits a Gaussian mixture over a continuous task-parameter space, weighted by absolute learning progress. It beat random task sampling on procedurally parameterised BipedalWalker and was robust to infeasible or irrelevant regions of task space (from paper, not re-verified this pass) — [arXiv 1910.07224](https://arxiv.org/abs/1910.07224)
- Graves et al. (ICML 2017) treat syllabus selection as a non-stationary multi-armed bandit (Exp3.S), rewarded by learning-progress signals. In some cases this halved the time to reach a satisfactory performance level (LSTM tasks, supervised, not RL) (from paper, not re-verified this pass) — [arXiv 1704.03003](https://arxiv.org/abs/1704.03003)

**Multi-task Atari with difficulty-based sampling (closest analogue to failure-rate allocation)**
- Sharma et al., "Learning to Multi-Task by Active Sampling", trains one agent online on 6- to 21-task Atari sets (seven multi-task instances), "sampling the harder tasks more than the easier ones" (abstract verified) — [arXiv 1702.06053](https://arxiv.org/abs/1702.06053):
  - Three variants: an adaptive method, a UCB bandit meta-learner, and an actor-critic meta-learner.
  - From the paper, not re-verified this pass: "harder" is measured as the gap between current score and a per-task target score. This is close in spirit to failure-rate allocation.
  - The abstract reports no numbers. The adaptive method is described as "extremely competitive".
  - Venue: the abstract page lists arXiv only. I believe it appeared at ICLR 2018, not verified.

**Simple theory of allocation**
- Kanitscheider et al. give a sample-count argument (full text verified) — [arXiv 2106.14876](https://arxiv.org/abs/2106.14876):
  - Take N tasks where only the current frontier task is learnable, and suppose that task needs H samples per batch.
  - Uniform sampling then needs an N-times larger batch, and "an even larger than N-times larger batch" because unlearnable tasks add noise without signal.
- The learnability score p(1-p) is the Bernoulli variance of success (full text verified) — [arXiv 2408.15099](https://arxiv.org/html/2408.15099v3)

**Restarts and start-state curricula**
- Salimans & Chen (2018) ran PPO with episodes reset to states along a single demonstration, moving the start point backwards over training. This learned Montezuma's Revenge. The idea is relevant because the rules allow restarts (from paper, not re-verified this pass) — [arXiv 1812.03381](https://arxiv.org/abs/1812.03381)

**Surveys**
- Curriculum learning for RL: [Narvekar et al., JMLR 2020, arXiv 2003.04960](https://arxiv.org/abs/2003.04960); [Portelas et al., IJCAI 2020, arXiv 2003.04664](https://arxiv.org/abs/2003.04664)

### Inferences
- **Failure rate (1-p) vs learnability p(1-p).** Under 1-p, a level at p~0 gets the most steps; the team caps it at 30-35%. Under p(1-p) it gets almost none until it is occasionally solved. In the 9-level run, 7-1 was probably near p~0 for a long time. A 1-p allocator then spends up to a third of the budget there while the passing levels lose share. This is consistent with the observed ~1.3x slowdown, but not proven by it.
- **A score change to test.** Replace 1-p with learnability, or with bidirectional LP over the flag rate, and keep a small uniform floor. The floor plays the same role as Kanitscheider's "90% on top 20%" rule, which exists to stop forgetting.
- **Scoring levels the agent cannot yet pass.** At p=0 the flag rate is a binary signal with no gradient of difficulty. Use a continuous progress signal for p instead: the fraction of the level's x-distance reached, or the success rate of passing the next death zone. Alternatively, treat (level, start checkpoint) pairs as "levels" for PLR or SFL. Then a hard level contributes learnable sub-problems (late start points) before the whole level is learnable.
- **Per-update overhead.** PLR's L1-GAE score is free to compute from the PPO rollout, because the team already computes GAE per env. Scoring each level by the mean |GAE| of its envs' rollouts needs no extra environment steps. SFL-style learnability needs success estimates, which the team already tracks.
- **Uniform vs adaptive.** With only 8-9 levels, uniform sampling's waste is at most a factor of about N (Kanitscheider's argument). Adaptive schemes should therefore give modest, not order-of-magnitude, gains at this scale. The order-of-magnitude claims (TSCL, Kanitscheider) come from settings with many tasks and strong dependencies between them.

### Gaps
- No peer-reviewed head-to-head comparison found of "allocate by failure rate with floor and cap" against PLR, LP or learnability on a small fixed task set (fewer than 10 tasks) with PPO from pixels. Sharma et al. is closest, but the abstract has no numbers and I did not verify the body.
- I did not verify PLR's per-game significance counts or its exact gain over uniform-sampling PPO alone (only the 76% figure with UCB-DrAC).
- No tight theoretical result found on optimal step allocation across tasks for policy-gradient RL. The available theory is bandit regret bounds for the teacher (Exp3.S/UCB), Robust PLR's equilibrium guarantee, and the N-fold sampling argument.
- Most UED results (ACCEL, SFL) use binary-outcome navigation domains, mostly with an LSTM or partial observability. Their transfer to Mario's dense x-progress reward is untested.

---

## 2. Negative transfer and gradient interference (PCGrad, GradNorm, CAGrad, PopArt, and whether capacity removes interference)

### Takeaway
The 2022-2025 evidence is consistent on two points:
- **Gradient surgery is a poor bet.** Specialised multi-task optimisers (PCGrad, CAGrad, GradNorm) rarely beat a well-tuned plain sum of losses with standard regularisation, and they cost one backward pass per task.
- **Capacity and architecture matter more.** In pixel-based multi-level PPO, the largest documented lever is the encoder: IMPALA-CNN and wider networks beat Nature-CNN in both sample efficiency and generalization on Procgen and CoinRun.

Reward-scale differences between tasks (PopArt) matter when per-task returns differ by large factors. Per-level gamma (0.9 vs 0.97) creates such a difference.

### Cited Findings
- **PCGrad** (Yu et al., NeurIPS 2020) projects each task's gradient onto the normal plane of any conflicting task gradient. It was evaluated with SAC on Meta-World MT10/MT50, not with PPO from pixels (from paper, not re-verified this pass) — [arXiv 2001.06782](https://arxiv.org/abs/2001.06782)
- **GradNorm** (Chen et al., ICML 2018) balances per-task gradient magnitudes. It is a supervised method (from paper, not re-verified this pass) — [arXiv 1711.02257](https://arxiv.org/abs/1711.02257)
- **CAGrad** (Liu et al., NeurIPS 2021) is conflict-averse gradient descent (from paper, not re-verified this pass) — [arXiv 2110.14048](https://arxiv.org/abs/2110.14048)
- **Kurin et al. (NeurIPS 2022)**, "In Defense of the Unitary Scalarization for Deep Multi-Task Learning" (abstract verified) — [arXiv 2201.04122](https://arxiv.org/abs/2201.04122):
  - Summing the task losses ("unitary scalarization"), combined with standard single-task regularisation and stabilisation, "matches or improves upon the performance of complex multi-task optimizers" in supervised and reinforcement learning.
  - Most specialised optimisers need per-task gradients, which adds memory, runtime and implementation overhead.
  - Many of them "can be interpreted as forms of regularization".
- **Xin et al. (NeurIPS 2022)**, "Do Current Multi-Task Optimization Methods in Deep Learning Even Help?", found no gains from specialised multi-task optimisers over tuned linear scalarization. The study is supervised only (from paper, not re-verified this pass) — [arXiv 2209.11379](https://arxiv.org/abs/2209.11379)
- **Multi-task PopArt** (Hessel et al., AAAI 2019) (abstract verified) — [arXiv 1809.04474](https://arxiv.org/abs/1809.04474):
  - Multi-task agents "can be dominated by tasks with dense or large-magnitude rewards". PopArt adaptively normalises each task's contribution so that all tasks have similar impact on learning.
  - A single IMPALA agent with one set of weights exceeded median human performance on Atari-57. The authors describe this as a first. It was also state of the art on DMLab-30.
  - The original single-task PopArt is [van Hasselt et al. 2016, arXiv 1602.07714](https://arxiv.org/abs/1602.07714).
- **Bigger, Regularized, Categorical (BRC)** (Nauman et al., 2025 preprint) (abstract verified) — [arXiv 2505.23150](https://arxiv.org/abs/2505.23150):
  - High-capacity value models trained with a cross-entropy (categorical) loss and conditioned on learnable task embeddings "address the problem of task interference in online RL".
  - Evaluated on 7 multi-task benchmarks with more than 280 tasks, including vision-based discrete control.
  - A search-engine summary of the paper body stated that naive scaling of multi-task SAC decreased aggregate performance. I did not verify this in the paper itself. BRC is off-policy and value-based, not PPO.
- **ScaleZero** (ICLR 2026, model-based UniZero extension) found a Mixture-of-Experts backbone most effective at alleviating gradient conflicts in a single multi-task model. A "Dynamic Parameter Scaling" curriculum stayed competitive using 71.5% of the environment interactions (search summary of the paper; not read in full) — [arXiv 2509.07945](https://arxiv.org/html/2509.07945v2); [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4f45d2471a82b3d674f3957ef6170996-Abstract-Conference.html)
- **Soft MoE** (Obando-Ceron et al., ICML 2024) let value-based deep RL networks (DQN/Rainbow on Atari) benefit from parameter scaling, where plain scaling did not. This is single-task evidence that architecture determines whether extra capacity helps (from paper, not re-verified this pass) — [arXiv 2402.08609](https://arxiv.org/abs/2402.08609)
- **Procgen** (Cobbe et al., ICML 2020) (full text verified) — [arXiv 1912.01588](https://arxiv.org/abs/1912.01588):
  - "larger architectures significantly improve both sample efficiency and generalization", and "the small Nature-CNN model almost completely fails to train".
  - Setup: IMPALA-CNN x1/x2/x4 vs Nature-CNN, 500 training levels, 200M steps, hard mode, 3 seeds.
  - When channels are scaled by k, the learning rate is scaled by 1/sqrt(k). Learning rate is the only hyperparameter varied between architectures.
- **Phasic Policy Gradient** (Cobbe et al., ICML 2021) separates policy and value optimisation into phases to reduce interference between the two objectives in a shared network. It reports clear sample-efficiency gains over PPO on Procgen (from paper, not re-verified this pass) — [arXiv 2009.04416](https://arxiv.org/abs/2009.04416)

### Inferences
- **Reading the measured k=1.3 slowdown.** The team measured that each level's own steps teach ~1.3x less once a 9th level is added. This is the signature of capacity or interference limits in a ~1.7M-parameter Nature-CNN.
- **Cheapest well-evidenced fix: the encoder.** Switch to IMPALA-CNN (x1 or x2), which keeps forward(obs)->(logits, value). Procgen and CoinRun show it is better than Nature-CNN on every training-set size tested. The cost is wall-clock per step, not environment steps.
- **Gradient surgery is unlikely to pay off here.** PCGrad or CAGrad across 9 levels needs 9 backward passes per minibatch, or per-level minibatches. Kurin and Xin suggest a tuned sum does as well. There is no published evidence of PCGrad helping PPO from pixels on game levels.
- **Reward scale across levels.** Mario reward (x-progress, clipped) has similar per-step scale across levels, so PopArt-style per-level normalisation matters mainly if per-level gamma is introduced: returns scale roughly as 1/(1-gamma), about 10 at 0.9 and about 33 at 0.97. Per-level normalisation of advantages is a cheaper alternative, because standard PPO advantage normalisation is batch-global.
- **What the team can measure itself.** The cosine similarity between per-level policy gradients on a held batch shows whether conflict actually exists before any method is adopted.

### Gaps
- I found no 2022-2026 peer-reviewed study that tests PCGrad, CAGrad or PopArt specifically with PPO from pixels on a small set of game levels. Evidence is from Meta-World (SAC), DMLab/Atari (IMPALA), or supervised learning.
- The BRC claim that "naive scaling hurts multi-task SAC" was not verified in the paper body.
- No measured parameter-count vs number-of-levels scaling law for PPO on distinct hand-made levels.

---

## 3. Catastrophic forgetting and continual RL, plus distillation and kickstarting from the team's own teachers

### Takeaway
The team's single-level fine-tuning (2-1) collapsed the other levels from 72% to 3-15% average flag rate. This is textbook catastrophic forgetting, and the literature remedy is cheap:
- **Rehearsal:** keep training on old tasks (CLEAR's replay, or simply a non-zero sampling share per level).
- **A distillation anchor:** a KL term toward a frozen copy of the old network, or toward per-level teachers.

Kickstarting from task-specific teachers is the best-evidenced way to merge single-level experts into one student. On DMLab-30, a student taught by multiple experts matched a from-scratch agent in "almost 10x fewer steps" and surpassed its final performance by 42%. That result comes from a large-scale IMPALA setting, and the student still needs its own environment rollouts.

### Cited Findings

**Forgetting and continual RL**
- **CLEAR**, "Experience Replay for Continual Learning" (Rolnick et al., NeurIPS 2019) (abstract verified) — [arXiv 1811.11682](https://arxiv.org/abs/1811.11682):
  - It mixes on-policy learning with off-policy learning from replay buffers of all past experience, plus behavioural cloning.
  - It "substantially reduced forgetting" in Atari and DMLab, kept new tasks learning quickly, needed no task boundaries, and matched methods that use task identities.
  - Randomly discarding data lets a small buffer perform "almost as well as an unbounded one".
  - From the paper, not re-verified: it is built on IMPALA/V-trace, uses about a 50/50 new/replay mix, and compares favourably with EWC and Progress & Compress.
- **EWC** (Kirkpatrick et al., PNAS 2017) adds a Fisher-weighted quadratic penalty that anchors weights important to old tasks. It was demonstrated on sequential Atari with DQN (from paper, not re-verified this pass) — [arXiv 1612.00796](https://arxiv.org/abs/1612.00796)
- **Progress & Compress** (Schwarz et al., ICML 2018) consolidates each newly learned task into a knowledge base by distillation, with an online-EWC penalty (from paper, not re-verified this pass) — [arXiv 1805.06370](https://arxiv.org/abs/1805.06370)
- **Learning-progress samplers and forgetting.** Bidirectional LP catches forgetting because a drop in success raises a task's priority. Unidirectional LP showed forget-and-rediscover cycles (full text verified) — [Kanitscheider et al., arXiv 2106.14876](https://arxiv.org/abs/2106.14876). TSCL likewise re-selects tasks whose performance is declining (abstract verified) — [arXiv 1707.00183](https://arxiv.org/abs/1707.00183)
- **Loss of plasticity** (Dohare et al., Nature 2024): standard deep-learning methods gradually lose the ability to learn in continual settings. "Continual backprop" (re-initialising a small fraction of low-utility units) maintains plasticity (from paper, not re-verified this pass) — [Nature 2024](https://www.nature.com/articles/s41586-024-07711-7)
- **Survey:** Khetarpal et al., "Towards Continual Reinforcement Learning: A Review and Perspectives", JAIR 2022 — [arXiv 2012.13490](https://arxiv.org/abs/2012.13490)

**Distillation and kickstarting**
- **Policy Distillation** (Rusu et al., ICLR 2016) (abstract verified) — [arXiv 1511.06295](https://arxiv.org/abs/1511.06295):
  - It distils RL policies into smaller networks at expert level, and merges several task-specific Atari policies into one network.
  - The multi-task distilled agent "outperforms the single-task teachers as well as a jointly-trained DQN agent".
  - The abstract gives no numbers.
  - The DQN teachers were trained offline at large scale, and distillation was supervised from teacher-generated data.
- **Actor-Mimic** (Parisotto, Ba, Salakhutdinov, ICLR 2016) trains one multitask network under guidance of several expert DQN teachers on Atari. The resulting representation accelerated learning on new games (from paper, not re-verified this pass) — [arXiv 1511.06342](https://arxiv.org/abs/1511.06342)
- **Distral** (Teh et al., NeurIPS 2017) motivates itself with the observation that multitask "gradients from different tasks can interfere negatively" (search summary of the paper):
  - It shares a distilled central policy with KL-regularised task policies, not shared parameters.
  - On DeepMind Lab 3D tasks it learned faster, reached better asymptotic performance, was more robust to hyperparameters and was more stable than multitask A3C baselines.
  - Sources: [arXiv 1707.04175](https://arxiv.org/abs/1707.04175); [NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/0abdc563a06105aee3c6136871c9f4d1-Paper.pdf)
- **Kickstarting** (Schmitt et al., 2018) (abstract verified) — [arXiv 1803.03835](https://arxiv.org/abs/1803.03835):
  - Previously trained teachers speed up training of a new student, with no constraint on teacher or student architecture. The method "self-regulates" so the student can surpass the teachers.
  - On DMLab-30 with multiple task-specific expert teachers, a single student matched a from-scratch agent in "almost 10x fewer steps" and surpassed its final performance by 42%.
  - From the paper, not re-verified: the mechanism is an auxiliary cross-entropy/KL term from teacher to student policy on the student's own trajectories. Its weight is annealed toward zero, tuned by population-based training.
- **Distilling Policy Distillation** (Czarnecki et al., AISTATS 2019) analyses distillation variants. It argues for student-driven trajectories (the student acts, the teacher labels) over teacher-driven data, with an entropy-regularised loss (from paper, not re-verified this pass) — [arXiv 1902.02186](https://arxiv.org/abs/1902.02186)
- **Proximal Policy Distillation (PPD)** (Spigler, TMLR 2025) (abstract verified) — [arXiv 2407.15134](https://arxiv.org/abs/2407.15134):
  - It combines student-driven distillation with PPO, using the extra reward the student collects during distillation.
  - Across Atari, MuJoCo and Procgen it improved sample efficiency and produced stronger students than student-distill and teacher-distill baselines.
  - It was more robust to imperfect teachers.
  - Code: sb3-distill, built on stable-baselines3.

### Inferences
- **Never fine-tune on one level alone.** Any single-level phase (for example 2-1) should keep a rehearsal share for every passing level, at least the current 3% floor and plausibly much more during the phase.
- **Add an anchor during that phase.** Add a KL penalty toward a frozen copy of the pre-fine-tune network, applied to states from the other levels. This is the on-policy analogue of CLEAR's behavioural cloning, or of Progress & Compress / Learning-without-Forgetting.
- **Kickstarting recipe for Mario:**
  - Each env collects student rollouts on its level.
  - Loss = PPO loss + lambda_t * KL(pi_teacher(level) || pi_student) on those states.
  - lambda_t is annealed to 0, for example over the first 1-3M steps.
  - The teacher for a level is the team's single-level network for that level (for example the gamma-0.97 2-1 net).
  - This also sidesteps the per-level gamma problem for the policy: the teacher already encodes the long-horizon behaviour.
- **Sample cost of distillation:**
  - Student-driven distillation (kickstarting, PPD) still consumes environment steps for student rollouts. The teacher only adds forward passes.
  - The published 10x figure is relative to from-scratch learning at DMLab scale. For 8-9 Mario levels with good teachers, a plausible guess is that the student needs a small fraction of a from-scratch run. This is extrapolation, not a reported number.
  - Pure offline distillation from stored teacher trajectories (Rusu-style) costs only the teacher-rollout steps. It is known to degrade under the state-distribution shift between teacher and student (Czarnecki), and the evaluation samples actions with random NOOP starts.
- **Budget accounting is a project-rule decision.** If the team's 10M limit counts steps that trained the teachers, distillation from separately trained teachers may not save budget. The team must decide whether teacher steps count toward "cumulative steps including any checkpoint it starts from".
- **A possible, untested explanation for the slowdown.** The restart from a 4M checkpoint, and the gradual slowdown as levels are added, are consistent with loss of plasticity as well as interference. This is speculative: no Mario-specific measurement.

### Gaps
- No published numbers found for distilling several single-level PPO teachers into one PPO student on Mario or a comparable platformer. No reported sample counts for "K teachers to one student" at a 10M scale.
- I did not verify the exact kickstarting budget (frames) or the annealing schedule.
- No study found that quantifies the rehearsal fraction needed to prevent forgetting in on-policy multi-task PPO, as opposed to off-policy replay as in CLEAR.

---

## 4. Per-task discount and horizon (mixing tasks that need different gamma)

### Takeaway
Established ways to train one network over several discount factors:
- **Index-conditioned family:** condition the network on an index for a family of (gamma, beta) values, with a bandit choosing among them (NGU/Agent57).
- **Many-gamma value heads:** learn value heads for many gammas at once (multi-horizon auxiliary heads, Fedus 2019; TD(Delta)).
- **Adapted gamma:** treat gamma as an adapted, input-conditioned quantity (meta-gradient RL).

For PPO the gamma choice affects only the advantage and value targets. Per-level gamma can therefore be done at training time without changing the forward(obs)->(logits, value) interface: compute per-env GAE with that level's gamma, and use separate value heads or per-level normalisation.

### Cited Findings
- **Agent57** (Badia et al., ICML 2020) trains a family of policies, each with its own (exploration weight beta_j, discount gamma_j) and conditioned on its index j. A sliding-window UCB meta-controller selects which member acts. Intrinsic and extrinsic value are learned with separate heads (from paper, not re-verified this pass) — [arXiv 2003.13350](https://arxiv.org/abs/2003.13350). The precursor, Never Give Up, introduced the (beta_j, gamma_j) conditioning — [arXiv 2002.06038](https://arxiv.org/abs/2002.06038)
- **Fedus et al. (2019)** found that learning value functions over multiple time horizons at once is an effective auxiliary task that "often improves over a strong value-based RL agent, Rainbow" (abstract verified) — [arXiv 1902.06865](https://arxiv.org/abs/1902.06865)
- **Meta-gradient RL** (Xu, van Hasselt, Silver, NeurIPS 2018) adapts gamma and lambda online by meta-gradient and conditions the value function on them (from paper, not re-verified this pass) — [arXiv 1805.09801](https://arxiv.org/abs/1805.09801)
- **TD(Delta)** (Romoff et al., ICML 2019) decomposes the value into components across time-scales, one per discount in an increasing sequence (from paper, not re-verified this pass) — [arXiv 1902.01883](https://arxiv.org/abs/1902.01883)
- **PopArt** normalisation per task keeps tasks with larger return magnitudes from dominating updates (abstract verified). This applies when per-level gamma changes the return scale — [arXiv 1809.04474](https://arxiv.org/abs/1809.04474)
- **Discount choice in benchmarks.** For reference, CoinRun used gamma=0.999 because an optimal agent needs 50-500 steps per level (full text verified) — [Cobbe et al. 2019, arXiv 1812.02341](https://arxiv.org/abs/1812.02341)

### Inferences
- **Simplest implementation.** Each env knows its level. Compute GAE with gamma_level (0.97 for 2-1, 0.9 elsewhere) and train either:
  - (a) one value head on per-level-normalised targets, or
  - (b) two value heads (gamma 0.9 and gamma 0.97), with the loss applied only to the head matching the env's gamma.

  forward(obs) can return the 0.9 head as "value". Evaluation never uses the value, so the interface rule is respected. The policy sees only pixels, but Mario levels are visually distinct (palette, tiles), so implicit level identification is plausible.
- **Alternative: one shared longer horizon.** Use one gamma for all levels (for example 0.95-0.97) with lambda below 1. However, the team found 0.9 better on most levels. An Agent57-style bandit over gamma per level is overkill for 9 levels and 10M steps.
- **Kickstarting covers the policy side.** Kickstarting from the gamma-0.97 2-1 teacher transfers the long-horizon behaviour without the student needing a 0.97 critic for 2-1. The per-level gamma machinery then matters only after the KL weight anneals away.

### Gaps
- No paper found that studies per-task gamma inside multi-task PPO specifically. The evidence is from value-based Atari agents (Agent57, Fedus, TD(Delta)) and IMPALA meta-gradients.
- I did not find quantitative effect sizes for multi-gamma heads in PPO or actor-critic from pixels.

---

## 5. Generalization across levels: number of training levels and IMPALA-CNN vs Nature-CNN (Procgen, CoinRun)

### Takeaway
Agents overfit strongly to small training sets. Procgen needs "as many as 10,000 levels" to close the generalization gap, and CoinRun overfits substantially below 4,000 levels.

The more transferable lessons for a fixed 8-9-level Mario set (pure multi-task memorisation, not generalization) are:
- **Encoder:** IMPALA-CNN beats Nature-CNN on both train and test at every training-set size tested. Wider IMPALA nets improve sample efficiency, and Nature-CNN can almost fail to train on Procgen.
- **More levels can help training:** past a threshold, training performance improves as the training set grows, which the authors attribute to an "implicit curriculum".

### Cited Findings
- **Procgen** (Cobbe, Hesse, Hilton, Schulman, ICML 2020) (full text verified) — [arXiv 1912.01588](https://arxiv.org/abs/1912.01588):
  - "agents strongly overfit to small training sets in almost all cases. To close the generalization gap, agents need access to as many as 10,000 levels."
  - "past a certain threshold, training performance improves as the training set grows", attributed to "the implicit curriculum provided by the distribution of levels".
  - The authors recommend 500 training levels for generalization benchmarks (hard mode, 200M steps). Easy mode is recommended at 25M steps, with a 200-level generalization protocol.
  - Even in a sequential-level setting, "agents become competent over the first several training levels … giving an illusion of meaningful progress", while test performance shows they learned "almost nothing" about the underlying distribution.
  - Model scaling: "larger architectures significantly improve both sample efficiency and generalization"; "the small Nature-CNN model almost completely fails to train". Setup: IMPALA-CNN x1, x2, x4 vs Nature-CNN, 3 seeds.
  - A single 200M-step Procgen run takes about 24 GPU-hours.
- **CoinRun**, "Quantifying Generalization in RL" (Cobbe et al., ICML 2019) (full text verified) — [arXiv 1812.02341](https://arxiv.org/abs/1812.02341):
  - PPO for 256M steps, 8 workers, training sets of 100-16,000 levels.
  - "substantial overfitting occurs when there are less than 4,000 training levels. Even with 16,000 training levels, overfitting is still noticeable."
  - "across all training sets, the IMPALA-CNN agents perform better at test time than Nature-CNN agents".
  - IMPALA-Large helped further, with "diminishing returns increasing the network size beyond IMPALA-Large", partly due to wall-clock cost.
  - The abstract lists L2 regularisation, dropout, data augmentation and batch normalisation as supervised-learning techniques that improve generalization in CoinRun. I did not extract per-method effect sizes.
- **IMPALA** (Espeholt et al., ICML 2018) introduced the residual "IMPALA-CNN" (15-layer, 3 residual stages) used in these comparisons, and trained one agent on DMLab-30 (from paper, not re-verified this pass) — [arXiv 1802.01561](https://arxiv.org/abs/1802.01561)
- **PLR on Procgen** was run in the 200-level / 25M-step easy protocol and improved test return, so adaptive level sampling also helps generalization (abstract verified for the gains) — [arXiv 2010.03934](https://arxiv.org/abs/2010.03934)

### Inferences
- **What the evaluation tests.** Mario evaluation uses the training levels themselves, with random NOOP starts and sampled actions, so it measures robust memorisation plus within-level variation, not held-out generalization. The Procgen level-count results matter mainly through the "implicit curriculum" effect: shared skills (jumping gaps, enemies) learned on one level speed up others. They do not set a required number of levels.
- **Architecture is the most directly transferable result.** Nature-CNN is the weakest encoder in both OpenAI studies. Switching to IMPALA-CNN, possibly with x2 width and the learning rate scaled by 1/sqrt(k) as in Procgen, is the best-supported change for fitting more levels into one network at a fixed step budget.
- **Bounding the gain.** The Procgen and CoinRun budgets are 25M-256M steps per game, far larger than the team's ~1M steps per level. The size of the IMPALA advantage at about 10M total steps over 9 levels is unmeasured.
- **Robustness to NOOP starts and sampled actions.** Light augmentation (for example random crop or shift, from the DrAC/RAD line of work; not researched here) and regularisation may improve robustness, per the CoinRun regularisation results.

### Gaps
- No published Procgen-style study with a small number (under 20) of distinct hand-designed levels and a budget around 10M steps.
- I did not extract exact numeric IMPALA-vs-Nature gaps from the figures (only plotted). Per-environment effect sizes are therefore not quoted.
- I did not verify the parameter counts of Nature-CNN vs IMPALA-CNN at 84x84 input.
