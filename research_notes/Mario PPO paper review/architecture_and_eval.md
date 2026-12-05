# Architecture, model scaling, CPU-emulator throughput, and sampled-policy evaluation for PPO on pixel games

Scope note: these notes cover primary-source evidence on (a) encoders and model scaling for on-policy RL from pixels, (b) throughput when the emulator runs on CPU, and (c) entropy and stochastic (sampled-action) evaluation. Where a number could not be verified from a fetched primary source in this session it is flagged "(unverified this session)" or moved to Gaps. Benchmark, budget and hardware are given for each claim where the source states them.

---

## Q1. IMPALA-CNN vs Nature-CNN, width/depth scaling, scaling laws and recent encoder work: how much gain at what compute cost?

### Takeaway
Across IMPALA (DMLab/Atari), CoinRun and Procgen, the 15-layer IMPALA ResNet beats the 3-layer Nature-CNN in training sample efficiency, not just generalization, and widening it x2/x4 helps further on Procgen. The cost is FLOPs (roughly 5-6x per forward/backward at 84x84), not parameters, and the gains were measured at 25M-256M+ steps on diverse level sets. Naively widening the dense layer hurts, and recent "scale the network" work (MoE, BBF-style scaling) is mostly value-based and has not shown gains for PPO.

### Cited Findings

**IMPALA (Espeholt et al., 2018): deep vs shallow encoders**
- Atari-57, per-game "experts", human-normalized median/mean: IMPALA shallow 93.2% / 466.4%; IMPALA deep 191.8% / 957.6%. A3C shallow 54.9% / 285.9%; A3C deep 117.9% / 503.6%. That is about 2x the median from the deep ResNet alone, for both algorithms — [IMPALA, Table 4](https://ar5iv.labs.arxiv.org/html/1802.01561)
- DMLab-30, mean capped human-normalized test score: IMPALA shallow 37.1% vs IMPALA deep 46.5% (deep + PBT 49.4%). The deep variant "performs better than the shallow network version" throughout training — [IMPALA, Table 3](https://ar5iv.labs.arxiv.org/html/1802.01561)
- The deep model is described as "15 convolutional layers and 1.6 million parameters" (Fig. 3 caption). The fetched text also gave a garbled "22 convolutional layers and 1.2 million parameters" for the small model, which is probably an extraction error — [IMPALA](https://ar5iv.labs.arxiv.org/html/1802.01561)
- Throughput: the shallow model reached 21K-24K frames/s on one machine (48 CPUs, 1 NVIDIA P100) and up to 250K frames/s distributed (500 CPUs, 1 GPU). The deep model ran about 30K frames/s on one GPU learner and 210K with 8 learner GPUs. Frame counts include the 4x action repeat — [IMPALA, Table 1 and text](https://ar5iv.labs.arxiv.org/html/1802.01561)

**CoinRun (Cobbe et al., 2019): Nature-CNN vs IMPALA-CNN, PPO, 256M timesteps, 5 seeds (Table 1, % levels solved)**

| Training levels | Nature train | Nature test | IMPALA train | IMPALA test |
|---|---|---|---|---|
| 100 | 99.45 | 66.79 | 99.39 | 66.58 |
| 500 | 97.85 | 70.54 | 99.16 | 80.25 |
| 1000 | 95.7 | 72.51 | 97.71 | 84.84 |
| 4000 | 90.18 | 78.35 | 97.7 | 95.87 |
| 16000 | 89.24 | 87.58 | 98.04 | 97.77 |
| Unbounded | 90.87 | 90.04 | 98.11 | 98.29 |

— [CoinRun, Table 1](https://ar5iv.labs.arxiv.org/html/1812.02341)
- "the IMPALA-CNN architecture is substantially more sample efficient." IMPALA-Large (5 residual blocks instead of 3, 2x channels) "performs even better", but there were "diminishing returns increasing the network size beyond IMPALA-Large" (no numbers given) — [CoinRun](https://ar5iv.labs.arxiv.org/html/1812.02341)
- Normalization and regularization on CoinRun (500 levels): "batch normalization offers a significant performance boost". L2 was best at w=1e-4 and dropout at p=0.1. Both narrow the generalization gap, dropout less so. The text gives no numbers — [CoinRun](https://ar5iv.labs.arxiv.org/html/1812.02341)
- PPO settings: gamma 0.999, lambda 0.95, 256 steps per rollout, 3 epochs, 8 minibatches, entropy 0.01, Adam lr 5e-4, 8 workers x 32 envs. Each reported point averages 10,000 test episodes — [CoinRun, App. D](https://ar5iv.labs.arxiv.org/html/1812.02341)

**Procgen (Cobbe et al., 2020): width scaling of IMPALA-CNN with PPO**
- IMPALA channels were scaled x1, x2 and x4, which scales parameters by about k^2. The learning rate was scaled by 1/sqrt(k), the only hyperparameter changed. "We find that larger architectures significantly improve both sample efficiency and generalization." Some games benefit more than others — [Procgen](https://ar5iv.labs.arxiv.org/html/1912.01588)
- "the small Nature-CNN model almost completely fails to train", at the same lr as the smallest IMPALA, on 64x64 RGB Procgen — [Procgen](https://ar5iv.labs.arxiv.org/html/1912.01588)
- Cost: 200M timesteps on one Procgen game takes about 24 GPU-hrs and 60 CPU-hrs; Easy mode (25M steps) takes about 3 GPU-hrs. PPO: 64 envs per worker (4 workers Hard, 1 Easy), 256 steps, 3 epochs, 8 minibatches, entropy 0.01, gamma 0.999, lambda 0.95, lr 5e-4. No frame stack (64x64x3 input); frame stack and LSTM were "fairly comparable" to the baseline. ALE runs used frame stack 4 — [Procgen, Table 1 / App.](https://ar5iv.labs.arxiv.org/html/1912.01588)

**PPG (Cobbe et al., 2021)**
- "Interference between policy and value function optimization can negatively impact performance when parameters are shared." Yet for PPO in Procgen "it is critical to share parameters between the policy and the value function". A single-network PPG variant "performs almost as well as PPG with a dual network" — [PPG](https://ar5iv.labs.arxiv.org/html/2009.04416)
- "performing 3 epochs per rollout is best in PPO" on Procgen. PPO "benefits from greater sample reuse only because the extra epochs offer additional value function training". PPG uses E_pi=1, E_V=1, E_aux=6 and is more sample-efficient than PPO "in nearly every environment" at 100M steps — [PPG](https://ar5iv.labs.arxiv.org/html/2009.04416)

**Scaling laws for single-agent RL (Hilton, Tang, Schulman, 2023)**
- On Procgen (CoinRun, StarPilot, FruitBot; easy and hard; 200M interactions), IMPALA-CNN width was scaled from 1/64x to 88x the default parameter count, and depth from 1 to 64 residual blocks per stack at 1/4 width — [Hilton et al. 2023](https://arxiv.org/html/2301.13442v2)
- "Intrinsic performance" scales as a power law in model size and in environment interactions. The exponent of optimal model size vs compute "varied between around 0.40 and 0.65 for Procgen", 0.66-0.80 for the MNIST toy task, and about 0.76 for Dota 2 — [Hilton et al. 2023](https://arxiv.org/html/2301.13442v2)
- "the optimal model size for RL for a given compute budget is consistently smaller than for generative modeling", in some cases by orders of magnitude. The compute model assumes cost is proportional to N·E and "ignores the compute required to run the environment" — [Hilton et al. 2023](https://arxiv.org/html/2301.13442v2)

**Recent encoder and scaling work (2022-2026)**
- Mixtures of Experts (Obando-Ceron et al., ICML 2024; DQN and Rainbow on Atari, 200M steps, IMPALA ResNet encoder): widening the penultimate dense layer hurts. For Rainbow, 1x to 8x width gives "a performance decrease of around 40%". Soft MoE (1 to 8 experts) gives about +20% IQM for Rainbow with "no noticeable difference in running time". PPO (Brax/MuJoCo, appendix): "We have not observed significant performance gains nor degradation with SoftMoE" — [Obando-Ceron et al. 2024](https://arxiv.org/html/2402.08609v3)
- Follow-up "Don't Flatten, Tokenize!" (Sokar and Obando-Ceron, ICLR 2025) attributes Soft MoE's gains mainly to tokenizing the encoder output instead of flattening it (search summary only; not read in full) — [search result pointing to arXiv 2410.01930](https://www.arxiv.org/pdf/2410.01930)
- BBF (Schwarzer et al., ICML 2023) reaches super-human Atari-100K performance by "scaling the neural networks used for value estimation" with design choices that enable that scaling. Value-based and sample-limited. The abstract does not give the encoder width, and I did not verify the commonly cited "IMPALA x4 width" detail this session — [BBF abstract](https://arxiv.org/abs/2305.19452)
- PPO with Nature-CNN on ALE (Moalla et al., NeurIPS 2024; 100M frames; no normalization layers): feature-rank decline "in five out of six ALE games and seven out of eight MuJoCo tasks". More epochs (4, 6, 8) speed up pre-activation norm growth and rank decline. An auxiliary Proximal Feature Optimization loss (L2 on change in pre-activations, coefficient 1 on ALE) reduces dead neurons and removed the performance collapse on NameThisGame and Phoenix. Sharing the actor-critic trunk helped dense-reward games but caused full collapse on Gravitar — [Moalla et al. 2024](https://arxiv.org/html/2405.00662v3)
- On-policy plasticity (Juliani and Ash, 2024; gridworld, CoinRun, Montezuma with RND): LayerNorm "resolves training plasticity loss but is inconsistent for generalization". "Soft shrink+perturb combined with LayerNorm performs the best" across settings. Regenerative regularization (pulling parameters toward their initial distribution) worked consistently. Resetting the final layer and plasticity injection did not — [Juliani and Ash 2024](https://arxiv.org/html/2405.19153v2)

### Inferences
- **The IMPALA cost is FLOPs, not parameters.** By my arithmetic, the IMPALA-CNN 16-32-32 at 84x84 input (3 stacks, each conv + maxpool + 2 residual blocks) is about 54M multiply-accumulates per forward pass. Nature-CNN (8x8/4, 4x4/2, 3x3/1, FC 3136 to 512) is about 9.4M. That 5.8x ratio matches the measured 6.3x (112.9 vs 17.9 ms). At 64x64 input IMPALA falls to about 0.58x, which matches 67 ms. So the cost is predictable, and halving IMPALA's first-stack resolution (64x64 or a stride-2 stem) is the main lever.
- Parameter counts are similar. IMPALA's FC from 32x11x11=3872 to 256 is about 1M parameters, plus about 0.1M in convs. Nature-CNN is about 1.7M. "Bigger" here means deeper and more compute, not more parameters.
- **Wall-clock cost on the current setup (estimate).** One update of 16 envs x 256 steps is 4096 samples. At 10 epochs x 16 minibatches that is 160 gradient steps: about 2.9 s with Nature-CNN vs about 18.1 s with IMPALA-84 (10.7 s at 64x64; 34.7 s for IMPALA 32-64-64). At about 250 steps/s end to end (16.4 s per update), switching to IMPALA-84 without other changes would roughly halve throughput (about 31-32 s per update, about 130 steps/s), so 10M steps would take about 21 h instead of about 11 h on the laptop.
- Cutting epochs from 10 to 3-4 (the Procgen, PPG and CoinRun setting; Moalla also links more epochs to faster representation collapse) would offset most of IMPALA's extra learner cost: about 48-64 gradient steps x 113 ms = 5.4-7.2 s per update.
- The literature's gains for IMPALA were shown on diverse procedural levels at 25M-256M steps. The CoinRun table shows that with few levels (100) both encoders reach about 99.4% training success at 256M steps. The architecture's advantage there is sample efficiency (speed of learning), not the final ceiling. For a fixed set of hand-designed levels at 10M steps, the expected gain is "reach the same flag rate in fewer steps", not a higher ceiling.
- If an encoder change is tried, the evidence-backed variant is IMPALA-CNN (optionally at 64x64 or x2 width with lr scaled by 1/sqrt(k)), not widening the FC 512 layer (MoE paper: widening dense layers hurts). LayerNorm or BatchNorm is plausible as a cheap add-on (CoinRun: BN helped; Juliani and Ash: LN helps train-time plasticity), but there is no PPO-on-Atari number for it.

### Gaps
- I found no paper with a direct Nature-CNN vs IMPALA-CNN PPO comparison on standard single-game Atari at 10M steps. Cleanba (arXiv 2310.00036) uses IMPALA-style networks for PPO on Atari-57, but the abstract gives no architecture ablation and I did not get the full text.
- Section 5.2 of Hilton et al. ("cost-efficient RL", on including environment cost when choosing model size) was not retrieved. I could not verify whether it explicitly recommends larger models when environment simulation dominates compute.
- I did not verify that BBF uses IMPALA at x4 width, nor any 2025-2026 PPO-specific encoder-normalization result with numbers (e.g., LayerNorm in PPO on Atari).

---

## Q2. Does a bigger encoder help more when one network must cover many levels? Is capacity the bottleneck at about 10M steps?

### Takeaway
The best direct evidence is CoinRun: as the number of distinct training levels grows, the Nature-CNN's training success drops from 99.45% (100 levels) to about 89-90% (8000+ levels), while IMPALA-CNN stays at about 98%. That is a capacity or representation limit of the small network under diversity, measured at 256M steps. Multi-task results are mixed: positive transfer on DMLab-30, but a large drop for a single multi-task Atari agent vs per-game experts. Nothing found tests capacity at about 10M steps on a handful of levels.

### Cited Findings
- CoinRun (PPO, 256M steps): Nature-CNN training performance falls with level count: 99.45 (100 levels), 97.85 (500), 95.7 (1000), 90.18 (4000), 88.94 (8000). IMPALA-CNN stays at 97.7-99.4 across all counts — [CoinRun, Table 1](https://ar5iv.labs.arxiv.org/html/1812.02341)
- IMPALA multi-task: on DMLab-30 the multi-task deep agent shows positive transfer ("outperforms IMPALA-Experts throughout training"). On Atari-57 the single multi-task deep agent reached 59.7% median HNS vs 191.8% for per-game deep experts, with no positive transfer reported — [IMPALA](https://ar5iv.labs.arxiv.org/html/1802.01561)
- Procgen: larger IMPALA widths (x2, x4) improve sample efficiency, with environment-dependent gains — [Procgen](https://ar5iv.labs.arxiv.org/html/1912.01588)
- Scaling laws: optimal model size grows with compute budget (exponent about 0.40-0.65 on Procgen), and RL's compute-optimal models are much smaller than in generative modeling. At small budgets, small models are compute-optimal under that paper's cost model, which excludes environment cost — [Hilton et al. 2023](https://arxiv.org/html/2301.13442v2)
- Deep RL networks under-use their parameters, which may explain why naive scaling fails. Widening dense layers degraded Rainbow by about 40% at 8x — [Obando-Ceron et al. 2024](https://arxiv.org/html/2402.08609v3)
- Effective capacity shrinks during PPO training: feature-rank decline and dead neurons in Nature-CNN PPO agents on ALE, accelerated by more epochs — [Moalla et al. 2024](https://arxiv.org/html/2405.00662v3). Plasticity loss is "pervasive under domain shift" for on-policy agents, which matters when the level mix or curriculum changes during training — [Juliani and Ash 2024](https://arxiv.org/html/2405.19153v2)
- Shared policy/value trunk: interference can hurt, but sharing was critical for PPO on Procgen — [PPG](https://ar5iv.labs.arxiv.org/html/2009.04416)

### Inferences
- With about 8-9 hand-made levels, diversity is closer to CoinRun's 100-level regime, where Nature-CNN still fits training levels at about 99% given enough steps. The CoinRun gap opens at thousands of levels. Pure representational capacity is therefore unlikely to be the main bottleneck. Sample efficiency under a 10M budget, and loss of effective capacity over training (rank collapse, plasticity loss under a changing level mix), are more likely culprits.
- A diagnostic to tell these apart, not taken from the literature: compare per-level learning curves of the multi-level net vs single-level runs at equal per-level steps, and track feature rank and dead-unit fraction of the 512-d layer (the Moalla et al. metrics). A multi-level curve that is slower but has a stable feature rank points to interference or sample budget. A falling rank points to collapse, which an encoder change alone would not fix.
- If the team switches to IMPALA, they should also lower epochs (3-4) and keep a shared trunk. The Procgen and PPG evidence favors sharing for PPO, and the Moalla evidence says more epochs accelerate collapse.

### Gaps
- I found no study isolating capacity vs interference for multi-level PPO at about 10M total steps on fewer than 10 fixed levels, and no Mario-specific architecture comparison in the primary literature.
- No source quantified how much IMPALA-x2/x4 helps at a 10M budget specifically. Procgen's scaling figures were at 25M (Easy) and 200M (Hard), and the numbers are in figures not captured here.

---

## Q3. Getting more environment steps per second when the emulator runs on CPU (EnvPool, Sample Factory, async vs sync, shared memory, frame skip, AMP/compile)

### Takeaway
On CPU-bound pipelines the wins come from (1) more parallel emulator processes up to about the number of cores, (2) async or double-buffered stepping so slow environments and GPU inference don't stall everyone, and (3) a lower Python/IPC overhead per step. On a 12-thread laptop, EnvPool async gave about 3x over a subprocess vector env for Atari, and Sample Factory reached 75% of the pure-simulation ceiling vs 22-38% for other frameworks. GPU-side tricks (torch.compile, CUDA graphs) give big speedups only when the learner, not the emulator, dominates.

### Cited Findings
- **EnvPool (Weng et al., NeurIPS 2022), pure-simulation FPS, Atari / MuJoCo:**

| Method | Laptop i7-8750H (12 threads) | Workstation Ryzen 9 5950X | DGX-A100 (EPYC 7742, 256 cores) |
|---|---|---|---|
| For-loop | 4,893 / 12,861 | 7,914 / 20,298 | 4,640 / 11,569 |
| Subprocess (gym vector) | 15,863 / 36,586 | 47,699 / 105,432 | 71,943 / 163,656 |
| Sample Factory | 28,216 / 62,510 | 138,847 / 309,264 | 707,494 / 1,573,262 |
| EnvPool sync | 37,396 / 66,622 | 133,824 / 380,950 | 427,851 / 949,787 |
| EnvPool async | 49,439 / 105,126 | 200,428 / 582,446 | 891,286 / 2,363,864 |

Atari frame counting follows IMPALA/SEED with frameskip 4. It is not explicit whether skipped frames are counted — [EnvPool, Table 1 / App. B](https://arxiv.org/html/2206.10558)
- EnvPool on why async helps: "the performance of the synchronous step is determined by the slowest environment execution time". Async (batch_size < num_envs) maximizes throughput and "has a considerable advantage when the environment execution time has a large variance" — [EnvPool](https://arxiv.org/html/2206.10558)
- End to end, CleanRL PPO on Breakout (8 envs) went from about 200 min (for-loop) to about 73 min (EnvPool sync) with the same sample efficiency, on a Ryzen 9 3900X + RTX 2060. The paper says rl_games trains Pong in "five minutes" on a laptop (i9-11980HK + RTX 3080 Mobile); the appendix says "under 2 min". The paper does not reconcile the two — [EnvPool](https://arxiv.org/html/2206.10558)
- **Sample Factory (Petrenko et al., ICML 2020):** on 36 cores + 1 RTX 2080 Ti, Atari peak 135,893 FPS, which is 74.8% of the 181,740 pure-simulation ceiling. Comparable figures: rlpyt PPO 68,880 (37.9%), SeedRL 39,726 (21.9%), RLlib IMPALA 22,440 (12.3%), DeepMind IMPALA 9,961 (5.3%). On 10 CPU cores + GTX 1080 Ti: Atari 48,016 FPS with 640 envs — [Sample Factory, Table 1 / A.2](https://ar5iv.labs.arxiv.org/html/2006.11751)
- Sample Factory's techniques:
  - Double-buffered sampling: envs split into two groups, so actions for group 2 are computed while group 1 steps.
  - Preallocated shared-memory tensors, with only indices sent through queues and "no data serialization".
  - Stateless policy workers that batch inference.
  - A custom C++ queue, because Python's multiprocessing.Queue "tends to occupy a significant portion of CPU time" at over 1e5 FPS; the custom queue is 20-30x faster.
  - Policy lag (5-10 SGD steps on average) handled with PPO clipping + V-trace.
  
  — [Sample Factory](https://ar5iv.labs.arxiv.org/html/2006.11751)
- **LeanRL (PyTorch Labs)**, CleanRL scripts on an H100 node: PPO Atari (EnvPool) went from 1,022 FPS (CleanRL) to 3,728 (LeanRL eager), 3,841 (+compile) and 6,809 (+compile+CUDA graphs). PPO continuous went 652 to 1,774. RL is "typically constrained by significant CPU overhead". CUDA graphs need all tensors on CUDA and static shapes — [LeanRL README](https://github.com/pytorch-labs/LeanRL)
- gym-super-mario-bros runs on nes-py. Standard env IDs repeat each action 4 frames, NoFrameskip IDs 1 frame, and the env only sends gameplay frames (no cut-scenes). The project notes a speedup from removing render calls. No FPS figures are published there — [gym-super-mario-bros on PyPI](https://pypi.org/project/gym-super-mario-bros)

### Inferences
- **Amdahl bound for the current pipeline.** At about 250 steps/s with Nature-CNN, the learner is about 2.9 s of a 16.4 s update (about 18%). Even an infinitely fast learner (AMP, compile, channels_last) could raise end-to-end throughput by at most about 1.2x. For the Nature-CNN, GPU-side optimization is low priority. Environment-side parallelism and overlap matter more.
- **With IMPALA the learner becomes the majority of time** (about 18 s of about 32 s), so learner-side optimization becomes worthwhile: fewer epochs, AMP/bf16, torch.compile or CUDA graphs, and channels_last. The LeanRL numbers show compile+cudagraphs mostly remove Python/launch overhead, which matters most for small nets and small minibatches. I found no measured AMP or channels_last speedups for small RL CNNs.
- **Data movement is not the bottleneck at this rate.** A 4x84x84 uint8 observation is about 28 KB, so 300 steps/s moves about 8.5 MB/s through IPC. Pickling over pipes is unlikely to be the bottleneck at hundreds of steps/s (Sample Factory's IPC concerns start at about 1e5 FPS). The 250-300 steps/s on 16-18 envs (about 1,000-1,200 emulated frames/s with frame skip 4) is more consistent with per-step Python work and preprocessing in each worker, synchronous waits on slow envs or resets, and too many processes per physical core. Benchmarking a single env's raw step rate (no render, no wrappers) vs the vector rate would show the ceiling.
- **On a Ryzen 7 7700 (8C/16T),** by analogy with EnvPool's ALE scaling, one process per env scales roughly with physical cores, with diminishing returns beyond. Async or double-buffered stepping (Sample Factory style, or Gymnasium's AsyncVectorEnv with shared-memory observations; that API was not re-verified this session) helps when episode resets or level loads make step times uneven.
- **Frame skip trades control precision for throughput.** Raising it would speed collection, but the reported failures under sampling are at precise jumps, so a coarser action grain risks those exact states. I found no NES/Mario-specific frame-skip study.

### Gaps
- I found no published steps/s benchmarks for nes-py or gym-super-mario-bros on any CPU, and no EnvPool or Sample Factory backend for NES.
- I found no primary-source measurements of mixed precision or channels_last on Nature-CNN-sized RL models. torch.compile evidence is limited to LeanRL on an H100 node (CPU core count left as "TODO" in the README).
- Blackwell (RTX 50-series) specific RL throughput numbers were not found.

---

## Q4. Entropy, policy sharpness and stochastic (sampled) evaluation; is a fixed temperature in forward() legitimate?

### Takeaway
Sampled evaluation is the norm for policy-gradient agents on Procgen (11 of 11 audited codebases that test on held-out levels sample actions). Argmax can be dramatically worse or better depending on how peaked the policy is, so the "action rule decides which policy is measured". Entropy regularization smooths optimization and protects against premature convergence, but residual entropy at the end of training directly costs return under sampling. Methods exist to control entropy toward a target (mostly SAC-style; few PPO examples). I found no paper that discusses folding a fixed temperature into the policy's forward pass as either standard practice or an exploit for policy-gradient evaluation. The closest precedents treat the evaluation action rule as an explicit protocol choice that must be reported.

### Cited Findings
- **Keshari (arXiv preprint, v2, 2 Oct 2026; not peer-reviewed).** PPO with an IMPALA-style 3-block CNN on Procgen easy (200 train / 100 held-out levels), 8M steps, 16 envs, entropy coefficient 0.01.
  - On miner, sampling from trained policies scores 5.93 on held-out levels vs a uniform-random floor of 1.17. "the argmax of the same weights scores 0.60, below the floor in all 6 runs."
  - At 8M steps, entropy is above 2.0-2.3 nats (max ln 15 = 2.708) in six of eight games, and "32–66% of that entropy lies on actions with identical effects", so raw entropy is an unreliable convergence diagnostic.
  - Audit: "all eleven that evaluate on held-out levels sample the test-time actions of their policy-gradient agents, nine with no explicit choice at the evaluation call site."
  - Recommendation: every reported result should "state its action rule".
  
  — [Keshari 2026](https://arxiv.org/html/2609.32532)
- **"Stochastic Policies, Deterministic Minds" (IJACSA vol. 16 no. 10, 2025).** PPO on 8 Atari games compared 11 evaluation policies, from argmax to high-entropy. Argmax gave the highest mean reward in 3 games and low-to-moderate entropy won in 5; the authors recommend treating evaluation entropy as a hyperparameter. Known only from a search-engine summary; the PDF could not be parsed, so numbers are unverified — [IJACSA paper](https://thesai.org/Downloads/Volume16No10/Paper_99-Stochastic_Policies_Deterministic_Minds.pdf)
- **Ahmed et al. (ICML 2019)** on entropy's role in optimization (MuJoCo Gaussian policies + gridworld):
  - "a policy with higher entropy can make the optimization landscape smoother". Higher-entropy training allowed about 10x larger learning rates and gave final policies with 22-88x higher mean reward on Hopper and Walker2d (no effect on HalfCheetah).
  - Decaying entropy "reduces the proportion of sub-optimal solutions found by the optimization procedure to 0" in the exact-gradient gridworld, where about 25% of initializations otherwise reached a sub-optimal policy.
  - Learning curves were evaluated deterministically (sigma=0), and the authors note deterministic performance exceeds online stochastic performance in their setting.
  
  — [Ahmed et al. 2019](https://ar5iv.labs.arxiv.org/html/1811.11214)
- **CoinRun:** extra stochasticity at training (a higher entropy bonus or epsilon-greedy) gives "a similar generalization boost" each, and helps more than other regularizers. It combined poorly with other regularizers "for unknown reasons" — [CoinRun](https://ar5iv.labs.arxiv.org/html/1812.02341)
- **Collapse is not only entropy collapse.** In PPO on ALE, representation collapse can occur while "the policy's entropy stays high, but its output is the same across states", which is distinct from "the typical entropy collapse". Trust-region violations ("excess ratio") grow with poor representations — [Moalla et al. 2024](https://arxiv.org/html/2405.00662v3)
- In on-policy plasticity experiments, the policy-entropy coefficient was not a significant predictor of train or test reward (GLM coef 1.63, p=0.083; -1.41, p=0.221). "In these longer training runs we did not find evidence of policy collapse" — [Juliani and Ash 2024](https://arxiv.org/html/2405.19153v2)
- **Target-entropy methods** (from search results; abstracts or summaries only):
  - TES-SAC starts the target entropy at its maximum and lowers it on a schedule once entropy stabilizes, for discrete SAC — [Target Entropy Annealing for Discrete SAC](https://ar5iv.labs.arxiv.org/html/2112.02852)
  - "Dissecting Discrete SAC" recommends an adaptive actor entropy coefficient and reports on fixed-target issues — [arXiv 2509.09838](https://arxiv.org/pdf/2509.09838)
  - A PPO variant scales the entropy coefficient by recent returns — [PPO with Adaptive Exploration, arXiv 2405.04664](https://arxiv.org/pdf/2405.04664)
  - A PPO application adds a squared-error penalty between policy entropy and a target — [arXiv 2212.06001](https://arxiv.org/pdf/2212.06001)
- **Evaluation protocols in ALE.** Deterministic ALE dynamics let agents memorize. Sticky actions were proposed because the deterministic ALE "does not effectively distinguish" robust closed-loop policies from memorization — [Machado et al., Revisiting the ALE](https://arxiv.org/pdf/1709.06009) (from search snippet)
- Precedents for a temperature at deployment (from prior knowledge; not re-fetched this session):
  - AlphaGo Zero uses temperature tau=1 for early self-play moves and an infinitesimal temperature (tau→0) otherwise and in evaluation — [Silver et al. 2017, Nature](https://www.nature.com/articles/nature24270) (unverified this session)
  - Policy distillation sharpens teacher outputs with a low softmax temperature — [Rusu et al. 2016](https://arxiv.org/abs/1511.06295) (unverified this session)

### Inferences
- **PPO already optimizes the right objective.** With no training/eval mismatch, PPO maximizes expected return of the sampled policy, which is exactly the fixed protocol's flag rate. Rare wrong actions at precise jumps mean the policy keeps probability mass on harmful actions in a few critical states, which is a credit-assignment and sample-count problem.
- **A global entropy bonus works against sharpness exactly there.** Annealing the coefficient to near zero late in training is consistent with Ahmed et al.: entropy helps early optimization, and decaying it avoids the sub-optimal-solution trap. Keshari shows that residual entropy at the end of training is common (more than 2 nats after 8M steps on Procgen), and under sampling it costs return directly.
- Risks of driving entropy very low: loss of exploration and plasticity, mainly if the level mix changes afterwards (Juliani and Ash). Representation collapse can also occur independently of entropy (Moalla), so monitoring entropy alone is insufficient. Per-state entropy at the known death zones (e.g., max action probability on frames before precise jumps) is a more targeted diagnostic than mean entropy; this is my inference, not from a source.
- **On a fixed temperature in forward().** Mathematically, a policy with logits z/T is just a different policy. Keshari's framing ("the action rule decides which policy is measured") and Machado-style protocol discussions treat the action-selection rule as part of the evaluated agent, and require it to be stated. Folding T into forward() makes the sampled policy differ from the one PPO trained, unlike a protocol-level argmax switch. The papers found neither endorse nor condemn doing so for policy-gradient agents.
  - Variants that keep the trained and evaluated policies identical are clearly within standard practice: training with the temperature included (a pure reparametrization), entropy annealing, target-entropy control, or distilling into a sharper policy (as in PPG's auxiliary phase or policy distillation).
  - Whether a post-hoc T in forward() is acceptable is a rules question for the course, not settled by the literature.

### Gaps
- I found no controlled study relating the final entropy of a PPO policy to sampled-evaluation success rate on Atari or NES with numbers. The IJACSA paper's per-game numbers could not be extracted.
- I found no primary source that explicitly discusses "temperature folded into forward()" for policy-gradient agents as either legitimate or an exploit.
- Target-entropy control for PPO in pixel games lacks a well-cited benchmark paper. Available examples are SAC-centric or application papers known only from abstracts or search summaries.
