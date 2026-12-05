# PPO improvements for pixel-based games: sample efficiency and final performance

Scope note: notes for a student team choosing a few changes for a Super Mario Bros PPO agent (shared Nature-CNN, 16-18 envs x 256 steps, 10 epochs, minibatch 256, clip 0.15, target_kl 0.03, lr 2e-4, no reward normalization, no value clipping, gamma 0.9, lambda 0.95-1.0, entropy 0.01 annealed, 10M-step budget, stochastic 20-episode evaluation). Primary sources were read from the papers' own text (PDF text extraction or arXiv HTML) unless marked otherwise. "PPO-normalized" means the score divided by PPO's score x 100 in the same paper.

## 1. What the large-scale empirical studies conclude, and where the current config disagrees

### Takeaway
On their benchmarks, the large studies rank learning rate, discount, initialization of the last policy layer, observation and value normalization, and whether policy and value share a network as the settings that matter most. Value clipping, Huber loss, advantage normalization and policy regularizers matter little or hurt. Andrychowicz et al. and Engstrom et al. used MuJoCo, not pixels, so the most transferable pixel-domain evidence comes from the Atari defaults (the 37-details blog) and from the Procgen work by Cobbe and Hilton. Against those references, the current config stands out in four ways: 10 epochs, which is far more sample reuse than the Atari defaults; no return normalization; gamma 0.9; and a shared trunk in which value gradients dominate.

### Cited Findings
**Andrychowicz et al. 2021, "What Matters in On-Policy RL" (ICLR 2021)**
- Scale: over 250,000 agents trained on five MuJoCo tasks (Hopper, HalfCheetah, Walker2d, Ant, Humanoid), with 1M or 2M environment steps per run. The score is the area under the learning curve, evaluated with the stochastic policy. These are continuous-control tasks, not pixels. — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Policy loss: "Use the PPO policy loss. Start with the clipping threshold set to 0.25 but also try lower and higher values." Clip 0.2-0.3 worked reasonably everywhere, and 0.1 or 0.5 was better on some environments. Trust-region-style losses were "crucial for good sample complexity", while plain PG and V-trace did worse under multiple epochs. — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Networks: separate value and policy networks performed better on 4 of 5 environments. There was no downside to a wider value network. They recommend "a wide value MLP (no layers shared with the policy)". — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Initialization: initializing the last policy layer with 100x smaller weights alone raised Humanoid performance by 66%. They recommend this init, and found that the general initialization scheme otherwise matters little. — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Normalization:
  - Observation normalization is "crucial" on 4 of 5 environments.
  - Value-function normalization "influences the performance very strongly". It is crucial on HalfCheetah and Humanoid, helps slightly on Hopper and Ant, and significantly hurts on Walker2d.
  - Per-minibatch advantage normalization has little effect.
  - Gradient clipping gives a small boost, and the exact threshold barely matters.
  - Recommendation: "check if value function normalization improves performance". — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Advantage and value loss: "Use GAE with λ = 0.9 but neither Huber loss nor PPO-style value loss clipping". Value clipping "hurts the performance regardless of the clipping threshold". — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Training setup:
  - Going over the data multiple times is "crucial for good sample complexity".
  - Shuffle transitions, and recompute advantages once per data pass, because stale advantages hurt and recomputing them performed best.
  - More parallel environments (shorter chunks, earlier bootstrapping) sharply hurt some tasks.
  - Larger minibatches did not hurt sample complexity.
  - The number of transitions per iteration matters "quite significantly". — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Discount: "Discount factor γ is one of the most important hyperparameters and should be tuned per environment (start with γ = 0.99)". — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Optimizer: use Adam with β1 = 0.9 and a tuned lr, with 3e-4 a safe default. Linear lr decay helped on 4 of 5 tasks but the gains were small, except about +15% on Ant. — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Regularization: no evidence that entropy or KL penalties or constraints help, except on HalfCheetah. The authors conjecture that PPO clipping plus a careful policy init make the entropy bonus redundant. — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)

**Engstrom et al. 2020, "Implementation Matters" (ICLR 2020)**
- "Code-level optimizations", meaning augmentations found only in implementations, "are responsible for most of PPO's gain in cumulative reward over TRPO". — [Engstrom et al. 2020](https://arxiv.org/abs/2005.12729)
- As summarized in the 37-details blog:
  - Engstrom found no evidence that value loss clipping helps.
  - Orthogonal init outperforms Xavier.
  - Lr annealing helps. — [Huang et al. 2022, 37 implementation details](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)

**Huang et al. 2022, "The 37 Implementation Details of PPO" (ICLR blog track)**
- Atari PPO defaults (openai/baselines ppo2):
  - 8 envs x 128 steps.
  - 4 minibatches and 4 epochs.
  - Adam lr 2.5e-4, linearly annealed to 0, with Adam eps 1e-5.
  - Clip 0.1, entropy 0.01, γ 0.99, GAE λ 0.95.
  - Global grad-norm clip 0.5.
  - Per-minibatch advantage normalization.
  - Value-loss clipping kept only for fidelity.
  - Orthogonal init: √2 for hidden layers, 0.01 for the policy head, 1 for the value head.
  - A shared Nature-CNN (3 conv layers plus a 512-unit FC) with reward clipping to {-1, 0, 1}. — [Huang et al. 2022](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- The blog notes the shared network "may suffer from competing objectives", citing PPG. It found separate networks clearly better on simple MuJoCo tasks but did not test separate networks on Atari. — [Huang et al. 2022](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- Scaling pixels to [0, 1] was anecdotally important: without it, KL "exploded" on the first update. — [Huang et al. 2022](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- Reference performance at 10M steps: CleanRL ~402 on Breakout, ~20.4 on Pong, ~2131 on BeamRider. A faithful PPO should reach about 400 on Breakout. — [Huang et al. 2022](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- The original PPO paper's Atari table used 8 actors x 128 steps, 3 epochs, minibatch 32x8, lr 2.5e-4 x α (annealed), clip 0.1 x α, VF coeff 1, entropy 0.01, γ 0.99 and λ 0.95. This comes from the PPO paper's Atari hyperparameter table and was not re-verified in this session. — [Schulman et al. 2017](https://arxiv.org/abs/1707.06347)

**Hilton, Cobbe and Schulman 2022, "Batch size-invariance for policy optimization" (NeurIPS 2022)**
- Practical advice for small batch sizes:
  - "By far the most important hyperparameter to tune is the learning rate (or Adam step size)."
  - "Consider setting the number of policy epochs ... to 1, at least initially."
  - Monitor the clipped fraction. Much less than 1% suggests increasing the iteration batch or using PPO-EWMA. "If it is much more than 10% with 1 policy epoch or 20% with multiple policy epochs, then this is often a sign that the learning rate is too high."
  - If advantage-std estimates oscillate by a factor of 10 or more, normalize using data from more iterations. — [Hilton et al. 2022](https://arxiv.org/abs/2110.00641)
- Batch size-invariance recipe: when the batch size is divided by c, divide the Adam step size by c and scale the EWMA center of mass by c. This requires 1 policy epoch. — [Hilton et al. 2022](https://arxiv.org/abs/2110.00641)
- They argue PPO is better viewed as a natural-policy-gradient method: "it does not matter how far from the behavior policy we move specifically, only that we stay close to some recent policy, or in other words, that we do not move too fast." — [Hilton et al. 2022](https://arxiv.org/abs/2110.00641)

### Inferences
- Config items that contradict or deviate from the cited recommendations:
  1. **10 epochs x 16 minibatches = 160 gradient steps per 4,096 samples.** Each sample is seen 10 times, against 3-4 in the Atari reference configs. Section 6 has further evidence that this level of reuse is not needed for the policy.
  2. **No reward or return normalization.** What Matters found value normalization a top-tier factor in both directions. PPG used normalization so that returns have roughly unit variance. Unnormalized returns are a plausible cause of the measured dominance of value-loss gradients in the shared trunk.
  3. **γ = 0.9.** This is far below every reference default (0.99 for Atari, 0.999 for Procgen in PPG). What Matters calls γ one of the most important settings to tune per environment. The dense x-progress shaping may justify a short horizon, but the choice is untested against the literature defaults.
  4. **GAE λ up to 1.0.** This is above the 0.9-0.95 recommended defaults (higher variance). It is a mild concern.
  5. **Shared trunk with value-gradient dominance.** Section 2 covers this.
- Config items that agree with the literature: no value clipping, orthogonal init, grad clip 0.5, lr in the 2e-4 to 2.5e-4 range with linear decay, advantage normalization (harmless), and the PPO clip loss.
- Unknown items to check in the code: Adam eps (1e-5 in the reference), a policy-head init scale of 0.01, pixel scaling to [0, 1], and recomputing advantages per epoch.

### Gaps
- What Matters and Engstrom were MuJoCo-only. No large-scale study of the same breadth exists for pixel-based on-policy PPO, so the transfer of their rankings to Atari or Mario is assumed, not shown.
- The full Engstrom paper (per-optimization ablation numbers) was not read. Only the abstract and the blog's summary were.

## 2. Separating or decoupling policy and value (PPG, DAAC/IDAAC, separate networks)

### Takeaway
On pixel-based Procgen, naively splitting into two networks hurts plain PPO, because the policy loses value-learned features. Decoupling the optimization while keeping feature sharing (PPG) gives the largest reported training-efficiency gain: 144.5 PPO-normalized train score at 25M steps in a third-party table, roughly +45%. The cost is about 2x parameters and several times more gradient compute per environment step. A cheap single-network variant of PPG, which stops value gradients from reaching the trunk during the policy phase, keeps "almost" all of the benefit.

### Cited Findings
**Phasic Policy Gradient (Cobbe, Hilton, Klimov and Schulman, ICML 2021)**
- PPG alternates two phases:
  - **Policy phase:** PPO on disjoint policy and value networks.
  - **Auxiliary phase:** distill value targets into the policy network through an auxiliary value head, with a behavior-cloning KL term (β_clone) that keeps the policy unchanged.
- Two central observations from the paper:
  - "Interference between policy and value function optimization can negatively impact performance when parameters are shared."
  - "Value function optimization often tolerates a significantly higher level of sample reuse than policy optimization." — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- Benchmark and settings: all 16 Procgen games, hard difficulty, 100M timesteps.
  - 4 workers x 64 envs x 256 steps.
  - lr 5e-4, γ 0.999, λ 0.95, entropy 0.01, clip 0.2.
  - Reward normalization on.
  - N_π = 32 policy iterations per phase, E_π = 1, E_V = 1, E_aux = 6, β_clone = 1. — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- Result: "PPG achieves significantly better sample efficiency than PPO in nearly every environment", compared against a PPO whose sample reuse and value/policy loss weight had been tuned by sweep. The paper gives only curves; the numeric effect size below comes from the DAAC paper. — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- Policy epochs: tuned PPO was best at 3 epochs. In PPG, "training with a single policy epoch is almost always optimal or near-optimal", which suggests "the PPO baseline benefits from greater sample reuse only because the extra epochs offer additional value function training." — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- Auxiliary epochs: more helped, tapering off around 6. Auxiliary phases that are too frequent (small N_π) hurt, so "relatively infrequent auxiliary phases are critical". — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- Shared versus separate in plain PPO on Procgen: "it is critical to share parameters between the policy and the value function in Procgen environments (see Appendix B)". The authors conjecture that high-dimensional (vision) input is why PPG is "most likely to outperform PPO" there. — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- Single-network PPG: detach the value gradient at the last shared layer during the policy phase, and let full value gradients flow during the auxiliary phase. This "performs almost as well as PPG with a dual network architecture" and removes the doubled parameter count. — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- A fixed KL penalty (β = 1) in place of clipping performed "remarkably similarly" in PPG. The authors suspect clipping matters more "when rewards are poorly scaled". — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- Compute cost, under the authors' hyperparameters:
  - PPO: 1 forward-only and 3 forward-backward passes per env step.
  - PPG: 1 forward-only and 7 forward-backward passes of both networks per env step.
  - A forward-backward pass costs 3x a forward-only pass. — [Hilton et al. 2022, footnote](https://arxiv.org/abs/2110.00641)

**DAAC and IDAAC (Raileanu and Fergus, ICML 2021)**
- Separate policy and value networks. The policy network has an advantage-prediction head instead of value gradients, and IDAAC adds an adversarial loss that makes the policy representation invariant to the level. Motivation: sharing "can lead to overfitting to spurious correlations" (instance-specific features such as level-dependent backgrounds). — [Raileanu & Fergus 2021](https://arxiv.org/abs/2102.10330)
- Table 1, Procgen easy, 200 training levels, 25M steps, 10 seeds, PPO-normalized mean:

  | Method | Train | Test |
  |---|---|---|
  | UCB-DrAC | 118.9 | 139.7 |
  | PPG | **144.5** | 152.2 |
  | DAAC | 131.0 | 162.3 |
  | IDAAC | 132.2 | **163.7** |

  — [Raileanu & Fergus 2021](https://arxiv.org/abs/2102.10330)
- The text claims DAAC/IDAAC "outperform all the baselines on both train and test". The paper's own Table 1 shows PPG higher on train (144.5 against 131-132), so the claim holds only on test. DAAC/IDAAC are generalization methods. PPG is the stronger sample-efficiency (train) method. — [Raileanu & Fergus 2021](https://arxiv.org/abs/2102.10330)

**Moalla et al. 2024, "No Representation, No Trust" (NeurIPS 2024)**
- Atari-5 plus Gravitar, 100M frames:
  - On dense-reward games (Phoenix, NameThisGame), a shared actor-critic trunk lowered feature norm and sometimes improved performance.
  - On sparse-reward Gravitar, and on Phoenix with 90% of rewards masked, sharing caused rank collapse and performance collapse. — [Moalla et al. 2024](https://arxiv.org/abs/2405.00662)

### Inferences
- The team's measurement that value gradients dominate policy gradients in the shared trunk is exactly the interference PPG identifies.
- Ranked by cost, the remedies are:
  - **(a) Cheapest:** single-network PPG detach. Stop value gradients at the trunk during PPO epochs. Then, every N updates, run a few auxiliary epochs on a buffer with value loss on all parameters plus a KL-to-old-policy term.
  - **(b) Simpler still:** normalize returns or lower vf_coef so that value gradients stop dominating. This is untested in these papers but follows from PPG's remark that the vf_coef trade-off has no good single value.
  - **(c) Full PPG:** two networks, roughly 2x memory and a large compute increase per env step. Wall-clock matters little at a 10M-step budget if environment stepping dominates.
- Naively separating the networks without the auxiliary distillation risks the Procgen result (separate worse than shared). Mario is pixel-based, so that risk applies.
- Mario's x-progress reward is dense. Moalla's evidence that sharing is acceptable in dense-reward games, and harmful in sparse ones, suggests the shared trunk is not catastrophic here. Interference rather than collapse is the likelier cost.

### Gaps
- PPG's own paper reports gains as curves only, with no aggregate number. The 144.5 figure comes from the DAAC paper and uses easy mode, 25M steps and 200 levels, not PPG's own hard-mode, 100M-step setting.
- No Atari (ALE) evaluation of PPG was found in this session.
- Wall-clock for PPG relative to PPO was not reported directly. Only pass counts were.

## 3. Value and return scaling: PopArt, return normalization, symlog/two-hot, value clipping

### Takeaway
Return and value scale is a first-order factor. In the multi-task setting, PopArt turned IMPALA from 59.7% to 110.7% median human-normalized on Atari-57, and from 0.3% to 107.0% without reward clipping. For a single net trained on 8-9 Mario levels with different return scales, per-level or global return normalization is the most directly supported change. Value clipping is not supported by any study reviewed. Symlog/two-hot targets are validated in DreamerV3, a world-model agent, not in PPO.

### Cited Findings
**Multi-task PopArt (Hessel et al., AAAI 2019)**
- A single IMPALA agent across all 57 Atari games, with figures labelled at 10B frames. Median human-normalized score:

  | Setting | IMPALA | PopArt-IMPALA |
  |---|---|---|
  | Atari-57, clipped rewards, random starts | 59.7% | **110.7%** |
  | Atari-57, clipped rewards, human starts | 28.5% | 101.5% |
  | Atari-57, unclipped rewards, random starts | 0.3% | **107.0%** |
  | Atari-57, unclipped rewards, human starts | 1.0% | 93.7% |

  — [Hessel et al. 2019](https://arxiv.org/abs/1809.04474)
- Without clipping, baseline IMPALA "barely" learns: the paper reports "no learning at all on at least 50% of the games". The cause is that tasks with large return scales dominate the shared network's updates. — [Hessel et al. 2019](https://arxiv.org/abs/1809.04474)
- DmLab-30, mean capped human-normalized: train 60.6% to 73.5%, test 58.4% to 72.8% with PopArt. — [Hessel et al. 2019](https://arxiv.org/abs/1809.04474)
- PopArt normalizes the value targets per task and rescales the value-head weights to preserve outputs. The policy gradient then uses scale-invariant advantages. — [Hessel et al. 2019](https://arxiv.org/abs/1809.04474)

**Return and value normalization in on-policy PPO**
- Value normalization is crucial on 2 of 5 MuJoCo tasks, helps slightly on 2, and hurts on Walker2d (Andrychowicz et al.). The authors suspect it acts "by changing the speed of the value function fitting". — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- PPG normalized rewards so "discounted returns have approximately unit variance". It attributes the need for clipping (versus a simple KL penalty) to poorly scaled rewards. — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)

**Value clipping**
- PPO-style value clipping "hurts the performance regardless of the clipping threshold" (MuJoCo). — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- Engstrom found no evidence that it helps. — [Huang et al. 2022](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)

**DreamerV3 (Hafner et al. 2023, Nature 2025)**
- symlog(x) = sign(x)·ln(|x|+1), applied to vector observations. Reward and critic use "symexp two-hot" regression: a softmax over exponentially spaced bins symexp([-20..20]), trained with cross-entropy against two-hot targets. The gradient size is therefore "decoupled from target size". — [Hafner et al. 2023](https://arxiv.org/abs/2301.04104)
- Actor advantages are divided by max(1, S), where S is the EMA (0.99) of the 5th-95th percentile range of λ-returns. The max(1, ·) scales down only large returns, so noise is not amplified under sparse rewards. — [Hafner et al. 2023](https://arxiv.org/abs/2301.04104)
- Entropy scale is fixed at 3e-4 in all domains, made possible by this return normalization. — [Hafner et al. 2023](https://arxiv.org/abs/2301.04104)
- Ablation on 14 tasks: every robustness technique helps on average. The world-model KL objective contributes most, return normalization next, then symexp two-hot. Each technique matters on some tasks and not others. — [Hafner et al. 2023](https://arxiv.org/abs/2301.04104)

### Inferences
- Mario levels differ in length and in obtainable x-progress, and the death penalty is 2x. Without normalization, levels with larger returns and the death spikes likely dominate the shared value regression. This is the PopArt multi-task failure mode in miniature, and it is consistent with the measured value-gradient dominance.
- Candidate changes, cheapest first:
  - (a) A running return-std normalization of rewards (the ppo2/PPG approach).
  - (b) PopArt with per-level statistics. A level-ID one-hot is needed only at training time for the value normalizer, which is allowed because the policy still takes only frames.
  - (c) The DreamerV3-style percentile advantage scaling max(1, S). This is a drop-in for advantage normalization that does not amplify noise when returns are small.
- Symlog/two-hot changes the value head to a categorical head. That still satisfies forward(obs) -> (logits, value) if the value is decoded inside forward, but PPO-specific evidence is lacking.

### Gaps
- No peer-reviewed PPO (on-policy, pixel) ablation of symlog/two-hot value targets was found in this session.
- Single-task, on-policy PopArt numbers (as opposed to multi-task IMPALA) were not retrieved.

## 4. Data augmentation for on-policy pixel RL (RAD, DrAC, random shift or crop)

### Takeaway
With PPO on Procgen, augmentation that is properly regularized (DrAC) improves both training return (about +20% PPO-normalized mean at 25M steps) and test generalization. Naively augmenting the PPO inputs (RAD) gives smaller train gains (about +9%) and can hurt with some augmentations. Mario evaluates on the training levels, so only the train-side gains are relevant, and they are modest.

### Cited Findings
**Raileanu et al. 2021, "Automatic Data Augmentation for Generalization in RL" (NeurIPS 2021)**
- Benchmark: all 16 Procgen games, easy mode, 200 training levels, 25M steps, 10 seeds. Mean PPO-normalized return:

  | Method | Train | Test |
  |---|---|---|
  | PPO | 100 | 100 |
  | RAD (best augmentation per game) | 109.1 | 131.3 |
  | DrAC (best augmentation per game) | 119.6 | 138.1 |
  | UCB-DrAC (automatic selection) | 118.9 | 139.7 |

  — [Raileanu et al. 2021](https://arxiv.org/abs/2006.12862)
- Medians are lower than means. For example, UCB-DrAC's train median is 102.3, so a few games carry the mean. — [Raileanu et al. 2021](https://arxiv.org/abs/2006.12862)
- DrAC adds two regularizers that make the policy (via KL) and the value invariant to the augmentation. The PPO loss itself uses un-augmented observations. — [Raileanu et al. 2021](https://arxiv.org/abs/2006.12862)
- "Not using the regularization terms, i.e. using RAD, significantly hurts performance relative to PPO" with grayscale and random-conv on Chaser, Miner and StarPilot. The reason given: RAD lacks a principled importance-sampling estimate of PPO's objective. — [Raileanu et al. 2021](https://arxiv.org/abs/2006.12862)
- The augmentation set was crop, grayscale, cutout, cutout-color, flip, rotate, random convolution and color-jitter. The best augmentation is game-specific (for example color-jitter for Ninja and crop for Dodgeball). Crop-DrAC, using crop on all games, reached a train mean of 112.8. — [Raileanu et al. 2021](https://arxiv.org/abs/2006.12862)

### Inferences
- For Mario, train-level gains are what count. The best case is DrAC with random shift/crop, at roughly +10-20% mean training return on Procgen at 25M steps, with game-dependent effects.
- Color-type augmentations make little sense on grayscale frames.
- Plain input augmentation inside the PPO ratio (RAD-style) is riskier. If tried, it should follow DrAC: augment only inside the value and KL regularizers.
- Augmentation also adds forward passes per update.
- Augmentation is a weaker candidate than the value/normalization fixes unless the stochastic evaluation reveals overfitting to start positions. The random 0-30 NOOP starts are a small source of distribution shift.

### Gaps
- No measured result was found for PPO with random shift on single-level Atari or Mario evaluated on the training environment, which is the Mario-like setting.
- RAD's original paper (Laskin 2020) reports mostly SAC/DMC results. Its ProcGen PPO numbers were not retrieved here.
- Atari-100k augmentation results (DrQ) are off-policy and were not used.

## 5. Plasticity loss and primacy bias in long and multi-level runs

### Takeaway
PPO does lose plasticity when the training distribution shifts. This is shown in a grid world, CoinRun, Slippery-Ant, and ALE games where PPO representations collapse. In on-policy settings the most reliable fixes are continuous ones: LayerNorm combined with soft shrink-and-perturb or L2-to-init ("regenerative") regularization, or a feature-change penalty (PFO). Periodic resets, the standard off-policy fix, are less consistent on-policy because there is no replay buffer to relearn from.

### Cited Findings
**Juliani and Ash 2024, "A Study of Plasticity Loss in On-Policy Deep RL" (NeurIPS 2024)**
- Setup: PPO on a grid world (5 seeds), CoinRun (Procgen), and Montezuma's Revenge with RND. Three distribution shifts: permute, window and expand. Plasticity loss appeared under all three shifts. — [Juliani & Ash 2024](https://arxiv.org/abs/2405.19153)
- Interventions that failed or hurt:
  - Final-layer reset failed in all three conditions.
  - Plasticity injection underperformed warm-start in all three.
  - CReLU helped only in two conditions.
  - ReDo was the worst regularizer. — [Juliani & Ash 2024](https://arxiv.org/abs/2405.19153)
- Interventions that worked:
  - L2, shrink+perturb, soft shrink+perturb, and regenerative regularization (L2 toward the initial weights).
  - LayerNorm fixed training plasticity but was inconsistent for generalization.
  - Best overall: soft shrink+perturb combined with LayerNorm. — [Juliani & Ash 2024](https://arxiv.org/abs/2405.19153)
- On Montezuma's Revenge, RND agents with soft shrink+perturb or regenerative regularization got higher reward than the RND baseline. This was a single comparison with no numbers in the text. — [Juliani & Ash 2024](https://arxiv.org/abs/2405.19153)
- Weight magnitude and the number of dead units correlate with reward loss. This is correlational. — [Juliani & Ash 2024](https://arxiv.org/abs/2405.19153)

**Moalla et al. 2024, "No Representation, No Trust" (NeurIPS 2024)**
- Benchmark: ALE Atari-5 plus Gravitar, 100M frames, constant lr. Over training:
  - Policy pre-activation norms rise.
  - Feature rank declines in 5 of 6 ALE games.
  - Performance collapsed in 3 of 6 ALE games. — [Moalla et al. 2024](https://arxiv.org/abs/2405.00662)
- "Increasing the number of epochs accelerates the increase of pre-activations norm." Collapse appears under all epoch settings if training runs long enough. — [Moalla et al. 2024](https://arxiv.org/abs/2405.00662)
- When representations are poor, clipping stops constraining updates: probability ratios fall far below 1-ε. This is the "trust issue". — [Moalla et al. 2024](https://arxiv.org/abs/2405.00662)
- PFO is an L2 penalty on the change in pre-activations relative to the behavior policy, untuned at coefficient 1 for ALE. It reduced dead neurons and norm growth, raised feature rank, and prevented collapse on NameThisGame and Phoenix. The authors call it their most consistent intervention. — [Moalla et al. 2024](https://arxiv.org/abs/2405.00662)
- Resetting Adam moments or using β2 = 0.9 raised rank but did not prevent collapse. — [Moalla et al. 2024](https://arxiv.org/abs/2405.00662)
- LayerNorm and weight decay were not tested. — [Moalla et al. 2024](https://arxiv.org/abs/2405.00662)

**Dohare et al. 2024, "Loss of plasticity in deep continual learning" (Nature)**
- Slippery-Ant: PyBullet Ant with friction resampled log-uniformly every 10M steps, 100M steps in total, 100 runs, with separate PPO networks.
  - Standard PPO showed a sawtooth of sharp drops after each change.
  - PPO+L2, PPO+shrink-and-perturb, and Continual PPO (continual backprop, which reinitializes low-utility units) all did "substantially better".
  - Continual PPO was best, with only a small drop over 100M steps. — [Dohare et al. 2024](https://arxiv.org/abs/2306.13812)
- In supervised experiments Adam worsened plasticity loss, with a dramatic drop in effective rank. The authors describe the RL results as preliminary. — [Dohare et al. 2024](https://arxiv.org/abs/2306.13812)

**Nikishin et al. 2022, "The Primacy Bias in Deep RL" (ICML 2022)**
- Periodic resets of the last layers, with relearning from the replay buffer. Atari-100k, SPR interquartile mean: 0.380 to **0.478**. DMC: SAC 501 to 656, DrQ 569 to 762. — [Nikishin et al. 2022](https://arxiv.org/abs/2205.07802)
- Agents with a higher replay ratio are "more prone to the primacy bias". The authors contrast their buffer-based recovery with ITER, which in on-policy, buffer-free settings has to use distillation from the previous network. — [Nikishin et al. 2022](https://arxiv.org/abs/2205.07802)

**Lyle et al. 2023 and Lyle et al. 2024**
- Lyle et al. 2023: plasticity loss is tied to changes in loss-landscape curvature and often occurs without saturated units. Validated on ALE. — [Lyle et al. 2023](https://arxiv.org/abs/2303.01486)
- Lyle et al. 2024: plasticity loss decomposes into several independent mechanisms. "Layer normalization plus weight decay" was the most effective combination, tested on synthetic tasks and ALE. — [Lyle et al. 2024](https://arxiv.org/abs/2402.18762)

### Inferences
- The Mario run adds levels sequentially into one network: 8 levels in about 10M steps, and a 9th costing about 3M more. That is structurally the "expand" shift studied by Juliani and Ash.
- The high cost of the 9th level is consistent with, but does not prove, reduced plasticity. A cheap diagnostic: log dead-unit fraction, feature rank and weight norm per level phase, all of which correlated with loss in Juliani and Ash and in Moalla.
- Moalla's finding that more epochs accelerate norm growth is a second reason to reduce the 10 epochs.
- Candidate, evidence-ranked changes:
  - (a) LayerNorm after the conv/FC layers, plus regenerative L2-to-init or soft shrink+perturb. Best on-policy evidence.
  - (b) PFO, which is one extra loss term.
  - (c) Avoid hard resets of heads, which failed on-policy.
- Within a 10M-step budget, effects may be small. Moalla's collapse appeared over 100M frames, so these changes matter most for the multi-level schedule rather than single-level runs.

### Gaps
- No study measured plasticity interventions for PPO at a budget of 10M steps or less, in a curriculum that adds levels.
- The Juliani and Ash CoinRun results are figures only, so no effect sizes are available.
- Dohare gives no numeric RL scores.
- Lyle 2023's specific intervention ranking was not retrieved (abstract only).

## 6. Learning-rate/KL control, entropy, epochs, and recent PPO variants

### Takeaway
The evidence favors fewer policy epochs (1-4) with a well-tuned lr over 10 epochs gated by KL early stopping. In PPG, extra PPO epochs helped mainly by training the value function. Clipping does not bound KL as epochs grow, and more epochs accelerate representation degradation. Recent PPO variants with Atari evidence (SPO, PPO-EWMA) give small or curve-only gains. None has the effect size of the value-related fixes.

### Cited Findings
**Epochs and sample reuse**
- Procgen, 100M steps: tuned PPO was best at 3 epochs per rollout. With value training decoupled, a single policy epoch was near-optimal. — [Cobbe et al. 2021](https://arxiv.org/abs/2009.04416)
- Hilton et al. recommend starting with 1 policy epoch. More than 20% clipped fraction under multiple epochs "is often a sign that the learning rate is too high". — [Hilton et al. 2022](https://arxiv.org/abs/2110.00641)
- More epochs accelerate pre-activation norm growth and representation collapse (ALE, 100M frames). — [Moalla et al. 2024](https://arxiv.org/abs/2405.00662)
- SPO's over-optimization test ran 8 to 1000 epochs early in training. PPO showed "excessively high average KL divergence", while SPO's KL stayed below its threshold. — [Xie et al., SPO, arXiv 2401.16025](https://arxiv.org/abs/2401.16025)
- Going over data multiple times is "crucial", based on MuJoCo with small models. — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)

**PPO-EWMA (Hilton et al. 2022)**
- The proximal (clipping or KL anchor) policy is an EWMA of the policy weights instead of the behavior policy.
- In a head-to-head on Procgen hard at 100M steps with 4 seeds, the benefit was "small but remarkably consistent". It outperformed the baseline on all 8 held-out environments for both PPO and PPG.
- Cost: +30% compute for PPO (+19% wall-clock in practice) and +2.3% for PPG. — [Hilton et al. 2022](https://arxiv.org/abs/2110.00641)
- The decoupled objective (separate behavior and proximal policies) made PPO robust to data up to about 8 iterations stale (more than 500k env steps). With the standard objective, even small staleness hurt. — [Hilton et al. 2022](https://arxiv.org/abs/2110.00641)

**SPO (Simple Policy Optimization)**
- SPO replaces ratio clipping with a KL-capped surrogate (d_max = 0.02). Atari setup: 10M steps, 8 actors, horizon 128, 8 epochs, 3 seeds. Pong, SpaceInvaders, Breakout and DemonAttack are named. — [Xie et al. arXiv 2401.16025](https://arxiv.org/abs/2401.16025)
- The paper claims better sample efficiency than the PPO variants in most environments. Atari results are curves only, with no table. — [Xie et al. arXiv 2401.16025](https://arxiv.org/abs/2401.16025)
- With deeper networks, PPO's KL grew and PPO "nearly fails" on Breakout and DemonAttack. — [Xie et al. arXiv 2401.16025](https://arxiv.org/abs/2401.16025)
- MuJoCo results are mixed: PPO is better on Ant over full training. — [Xie et al. arXiv 2401.16025](https://arxiv.org/abs/2401.16025)

**Truly PPO and PPO-λ**
- Truly PPO (Wang, He and Tan, UAI 2019) argues that PPO "could neither strictly restrict the likelihood ratio ... nor enforce a well-defined trust region". It proposes a rollback clip and a trust-region-triggered clip, and claims gains in sample efficiency and performance. The abstract gives no numbers. — [Wang et al. 2019](https://arxiv.org/abs/1903.07940)
- PPO-λ (adaptive clipping, 2018) is reported to be more sample-efficient than PPO on 5 of 6 Atari games. This comes from a search-result summary and was not verified against the paper. — [Chen et al. 2018](https://arxiv.org/abs/1804.06461)

**Learning rate**
- Learning rate is "by far the most important hyperparameter". — [Hilton et al. 2022](https://arxiv.org/abs/2110.00641)
- The lr strongly influences performance, and linear decay gives small gains. — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)

**Entropy**
- Entropy bonuses and KL regularizers gave no significant benefit on MuJoCo, except HalfCheetah. — [Andrychowicz et al. 2021](https://arxiv.org/abs/2006.05990)
- The Atari default is a constant 0.01. — [Huang et al. 2022](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- DreamerV3 uses a fixed 3e-4, but only together with return normalization. — [Hafner et al. 2023](https://arxiv.org/abs/2301.04104)

### Inferences
- **Epochs.** With 10 epochs and target_kl 0.03, many updates are likely cut short. The epochs that do run push much of their capacity into value fitting through the shared trunk, which matches the measured value-gradient dominance.
  - Easiest test: 3-4 epochs (Atari and Procgen references), or E_π = 1-2 for the policy with extra value-only epochs (PPG logic), at the same lr.
  - Expected effect: roughly 2-3x less update compute, with no loss of sample efficiency in the reference studies. The Mario-specific outcome is untested.
- **KL scaling.** The team's measured KL ∝ lr² fits the natural-gradient view (Hilton): step size should be controlled by "not moving too fast". A KL-adaptive lr controller is a reasonable implementation of that.
  - Hilton's clipped-fraction bands give a simpler diagnostic: 1-10% for 1 epoch and up to about 20% for multiple epochs.
- **Entropy.** Evaluation samples actions stochastically, so final policy entropy directly affects flag rate. The annealing to 0.001-0.002 is well motivated for this evaluation, even though entropy bonuses showed little benefit in the studies, which used deterministic or other evaluation regimes.
- **Variant ranking.** PPO-EWMA is the only recent variant with consistent, multi-game, pixel-based evidence, but its gain is small. SPO is mainly relevant if the network is made deeper (for example a ResNet trunk), where PPO's KL control degrades.

### Gaps
- No 2023-2026 peer-reviewed PPO variant with Atari-57 or Procgen-16 aggregate numbers clearly beating tuned PPO was found in this session.
- SPO's venue and Atari game count could not be confirmed from the text read. The checklist was a template with TODO answers.
- No direct study of KL-early-stopping at target_kl around 0.03 with many epochs, compared against fewer epochs on pixels, was found.
- No pixel-domain study of entropy annealing schedules with effect sizes was found.

## 7. Self-imitation learning and reusing rare successes on-policy

### Takeaway
Self-imitation learning (SIL) gave a large boost to A2C on Atari, raising the median human-normalized score from 96.1% to 138.7% over 49 games at 50M steps. It helps most on hard-exploration and delayed-reward tasks. With PPO it is shown only on MuJoCo, where it helps 3 of 6 tasks, with a larger gap when rewards are delayed. It fits Mario's rare flag completions on hard levels and is training-only.

### Cited Findings
**Oh et al. 2018, "Self-Imitation Learning" (ICML 2018)**
- SIL adds an off-policy loss that imitates past transitions only where the stored return R exceeds the current value V(s), using clipped (R − V)+ weights and a prioritized replay of good episodes. — [Oh et al. 2018](https://arxiv.org/abs/1806.05635)
- Atari, 49 games, 50M steps (200M frames):

  | Agent | Median human-normalized | Games above human |
  |---|---|---|
  | A2C | 96.1% | 23 |
  | A2C + SIL | **138.7%** | 29 |
  | ACPER (A2C with prioritized replay, ACER objective) | 46.8% | 18 |

  SIL improved A2C on 35 of 49 games and 11 of 14 hard-exploration games. — [Oh et al. 2018](https://arxiv.org/abs/1806.05635)
- Hard-exploration scores for A2C+SIL against count-based exploration agents, with numbers read from plots: Montezuma's Revenge 2500 (A3C+ 273), Private Eye 33069, Gravitar 8684, Venture 6439, Freeway 34. — [Oh et al. 2018](https://arxiv.org/abs/1806.05635)
- PPO+SIL improved PPO on Swimmer, Walker2d and Ant out of 6 MuJoCo tasks. The gap was larger on delayed-reward variants, where reward is given every 20 steps, because SIL "captures such rare experiences". — [Oh et al. 2018](https://arxiv.org/abs/1806.05635)
- Plain off-policy replay with ACER-style correction (ACPER) did much worse than SIL. That points to SIL's "only imitate when better than expected" filter as the key ingredient, not replay itself. — [Oh et al. 2018](https://arxiv.org/abs/1806.05635)

### Inferences
- For Mario, a 9th level costing about 3M steps suggests the flag is rarely reached early in training. SIL could store successful (or high-x) trajectories and add a SIL loss term alongside PPO's.
- SIL is training-only and needs no external data, so it is within the rules.
- SIL also adds value regression toward high observed returns. That could further increase value-gradient dominance in a shared trunk, so pair it with the normalization fixes from section 3.
- With dense x-progress reward, SIL's gain may be smaller than on sparse Atari games. The paper notes the smallest gains on dense-reward tasks.

### Gaps
- No PPO+SIL result on pixel-based or Atari tasks was retrieved, and the only PPO+SIL evidence is on MuJoCo.
- Follow-up SIL variants (for example generalized or diverse SIL) and Go-Explore-style return-to-state methods were not researched in this session.
- No evidence was found on how SIL interacts with stochastic-policy evaluation.
