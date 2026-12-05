# Prior RL work on Super Mario Bros (NES) from pixels: results, budgets, tricks

Scope note: sources were read in full where possible (Pathak 2017 and Burda 2018 PDFs were text-extracted; uvipen's train.py / env.py / test.py were read as code). README-only claims with no logs are marked **[unverified README]**. Search-snippet-only items are marked **[snippet only]**. Researched 2 Dec 2026.

## 1. Which papers/projects train Mario agents from pixels, and what exactly did they achieve (levels, success rate, how measured, deterministic vs stochastic)?

### Takeaway
No peer-reviewed paper reports "levels passed at a measured success rate" on NES Mario from pixels with extrinsic reward. The two well-known papers (Pathak 2017 ICM, Burda 2018 large-scale curiosity) are **reward-free exploration** studies that report distance or "levels discovered". The headline numbers people quote ("31/32 levels") come from hobby GitHub READMEs: one model per level, one greedy episode, no success rate. A 7-action PPO net passing 8 levels at >=80% under **stochastic** 20-episode evaluation is therefore a stricter claim than anything in the public record I found.

### Cited Findings

**Peer-reviewed / arXiv papers**
- **Pathak et al. 2017, ICM (ICML 2017).** Environment is the classic NES game via "(Paquette, 2016)". The action space was reparametrized "into 14 unique actions". Training is curiosity-only: "All our experiments on Mario are trained using curiosity signal only, without any reward from the game." — [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)
- Pathak 2017 setup: 42x42 grayscale input with the current frame stacked with the 3 previous frames. They used "action repeat of six in Mario", but at inference they "sample the policy without any action repeat". A3C with "twenty workers". The network is 4 conv layers (32 filters, 3x3, stride 2) feeding an LSTM with 256 units. — [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)
- Pathak 2017 result: "our Mario agent can learn to cross over 30% of Level-1" with no extrinsic reward, and it learned to kill and dodge enemies on its own. Table 1 (mean distance ± stderr, curiosity only): Level-1 from scratch after 1.5M iterations = 711 ± 59.3. Level-2 run "as is" = 31.9 ± 4.2, fine-tuned 1.5M = 466 ± 37.9, scratch 1.5M = 399.7 ± 22.5, scratch 3.5M = 455.5 ± 33.4. Level-3 run "as is" = 319.3 ± 9.7. Fine-tuning from Level-1 beat training Level-2 from scratch, "even when training for more iterations than pre-training + fine-tuning combined". No level completions are reported. — [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)
- **Burda, Edwards, Pathak, Storkey, Darrell, Efros 2018, "Large-Scale Study of Curiosity-Driven Learning" (ICLR 2019).** PPO with pure curiosity, no extrinsic reward and no `done` signal. "Due to 100x longer training and using PPO … our agent is able to pass several levels of the game." Going from 128 to 2048 parallel environments "performs much better … discovering 11 different levels of the game, finding secret rooms and defeating bosses". The x-axis of that figure "is the number of gradient steps, not the number of frames", so they make no sample-efficiency claim. — [arXiv 1808.04355](https://arxiv.org/abs/1808.04355)
- Burda 2018 transfer: they pre-trained on 1-1 with curiosity only and fine-tuned on 1-2 ("strong transfer") and on 1-3 (weaker; "a color scheme shift from day to night"). — [arXiv 1808.04355](https://arxiv.org/abs/1808.04355). The two papers disagree on which early level is the dark one. Pathak calls *Level-2* the "night world" and Level-3 "day world with sunlight" ([arXiv 1705.05363](https://arxiv.org/abs/1705.05363)). Burda calls 1-2 a "day" level and 1-3 "night" ([arXiv 1808.04355](https://arxiv.org/abs/1808.04355)). They probably used different emulators or level indexing.
- **Arimura, Li, Togelius, "Stack more levels" (arXiv 2611.16175, 12 Nov 2026, IEEE).** PPO trained on N ∈ {100, 1k, 10k, 50k} PCG levels and tested on 1000 held-out levels. These are **Mario AI framework PCG levels, not the NES game**. Evaluation is one life, "best-of-10": a level counts as won "if any of 10 stochastic rollouts reaches the goal". Runner-persona win rate went from 9.1% (100 levels) to 64.8% (50k). Collector went from 20.2% to 85.5%. Killer peaked at 82.3% (10k levels), then fell to 68.0% (50k). Each tenfold increase in training levels multiplies win odds by 3.70 (runner), 2.83 (killer) and 4.34 (collector). Their framing: "it remains unclear whether any agent can reliably play Super Mario Bros in a real-time model-free setting and win unseen levels." — [arXiv 2611.16175](https://arxiv.org/abs/2611.16175)
- **Ponnock & Ho 2026 (arXiv 2606.29511).** World 1-1 reimplemented as a discrete 212x14 tile grid with 3 actions. This is **not pixels and not NES**. Monte Carlo reached a 94.9% ± 1.5% win rate vs DQN at 76.4% ± 3.4% (4 agents × 3 level versions × 5 seeds). The canonical segment order of 1-1 converged fastest of 12 curriculum permutations. — [arXiv 2606.29511](https://arxiv.org/abs/2606.29511)
- **RAMario (arXiv 2305.09655, 2023).** Reptile meta-learning vs PPO vs DQN on World 1-2. It reports only "best total distance … ~1732 (PPO), ~1840 (DQN) and ~2300 (RAMario)" after "1M episodes". There are no completion rates and few hyperparameters. This is a low-rigor source. — [arXiv 2305.09655](https://arxiv.org/abs/2305.09655)
- **Mario AI Benchmark / competition (Karakovskiy & Togelius, TCIAIG 2012; Togelius et al., AI Magazine 2013).** It runs on the Java "Infinite Mario" framework, not the NES game. The strongest agents were planners, e.g. Baumgarten's A*, which "require access to a fast forward model" ([arXiv 2611.16175](https://arxiv.org/abs/2611.16175)). Controllers using online learning reportedly "performed poorly" in 2009, which led to a separate Learning track. That track then had too few submissions for official results in 2011/2012 **[snippet only]** — [AI Magazine 34(3) 2013](https://ojs.aaai.org/index.php/aimagazine/article/view/2492)

**Open-source projects (NES, gym-super-mario-bros / nes-py)**
- **uvipen (Viet Nguyen) Super-mario-bros-PPO-pytorch.** The README claims PPO "could complete 31/32 levels". It has a section "Why there is still level 8-4 missing?" and says the earlier A3C "could only complete 19/32 levels". Mazes 4-4, 7-4 and 8-4 force backtracking on a wrong path. "With some hardcore setting for the environment, the first 2 levels are solved." **[unverified README: no logs, no success rates]** — [GitHub uvipen PPO](https://github.com/uvipen/Super-mario-bros-PPO-pytorch)
- uvipen evaluation is **one greedy episode**. test.py uses `action = torch.argmax(policy).item()` and stops at the first `flag_get`. Training is per level (`train.py --world 5 --stage 2`), so it is **one network per level**. — [test.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/test.py), [README](https://github.com/uvipen/Super-mario-bros-PPO-pytorch)
- The numz fork of the same repo reports "29/32 levels" for PPO and "9/32" for A3C, probably copied from an older version of the README **[snippet only]** — [GitHub numz](https://github.com/numz/Super-mario-bros-PPO-pytorch). The uvipen A3C README says "complete 9 stages" first and later "19 stages could be completed" after a contributor sent trained weights. — [GitHub uvipen A3C](https://github.com/uvipen/Super-mario-bros-A3C-pytorch)
- **dgriff777/SuperMarioRL (A3G, a GPU A3C).** Claims "You can also train one model to play all the levels successfully" and "to win each level quickly, often under an hour, with just one or two GPUs with a 20-core CPU". The README shows GIFs of all 32 levels but **no per-level success rates or step counts** **[unverified README]**. — [GitHub dgriff777](https://github.com/dgriff777/SuperMarioRL)
- **SilvioBaratto/mario_rl_ppo (SB3 PPO, pixels, SIMPLE_MOVEMENT 7 actions).** One model trained on 1-1..1-4 plus whole-game episodes, about 17.9M timesteps with 10 envs. Greedy evaluation, 10 episodes per level: 1-1 100%, 1-2 90%, 1-3 100%, 1-4 90%. A single-level 1-1 model (1M steps) reaches only x≈190 on 1-2, x≈420 on 1-3 and x≈230 on 1-4. **[README with tables; single seed]** — [GitHub SilvioBaratto](https://github.com/SilvioBaratto/mario_rl_ppo)
- **yumouwei (SB3 PPO).** Uses a **RAM-derived 13x16 tile grid, not pixels**, with an MLP of 2×64 units. 10M steps per model (about 4.5 h on an M1). It clears only 1-1 (n_stack 2 and 4; n_stack 1 gets stuck). The 1-1 model fails on 1-2 (a higher wall), 4-1 (a wider pit) and 5-1 (it tries to stomp a Piranha Plant). — [GitHub yumouwei](https://github.com/yumouwei/super-mario-bros-reinforcement-learning)
- **Official PyTorch Mario tutorial (DDQN).** Uses 2 actions (right, right+A), 84x84 gray, skip 4, stack 4, gamma 0.9, lr 2.5e-4, replay 100k, batch 32, ε decay 0.99999975 to a floor of 0.1. It recommends "at least 40,000 episodes" and reports no success numbers. — [PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html)
- A Stanford CS224R student project reportedly had PPO complete 1-1 "96.32% of the time". The PDF returned 404 when fetched, so this is **[snippet only, unverified]** — [CS224R project (404)](https://cs224r.stanford.edu/projects/pdfs/CS224R_Project-1.pdf)

**Environment definitions (important for comparability)**
- gym-super-mario-bros 7.4.0 (21 Jun 2022, the version most past work used) has reward r = v + c + d. Here v is the x-delta, c is the clock penalty, and d = −15 on death, with the total "clipped into the range (-15, 15)". ROM modes are v0 standard, v1 downsample, v2 pixel and v3 rectangle. Single-stage envs give one life. `SuperMarioBrosRandomStages` "randomly selects a stage and allows a single attempt to clear it", and a `stages` list can restrict the pool. — [PyPI 7.4.0](https://pypi.org/project/gym-super-mario-bros/7.4.0/)
- gym-super-mario-bros **9.x (released 10 Jun 2026)** changed the progress reward. Progress "is rewarded only when the agent reaches a new best position for the attempt". It adds score, coin, powerup and other terms when RAM counters exist, keeps the ±15 clip, defaults to the "full NES action space of 256 discrete actions", and adds SMB2-USA and SMB3. — [PyPI current](https://pypi.org/project/gym-super-mario-bros/), [GitHub Kautenja](https://github.com/Kautenja/gym-super-mario-bros)

### Inferences
- The "31/32" figure is a best case: one specialist net per level, cherry-picked learning rates, and one argmax episode. On a deterministic emulator with no NOOP randomization, one greedy rollout always gives the same outcome, so it is not a success rate. The project's protocol (20 sampled episodes, 0–30 NOOPs, >=0.8 flag rate, one shared net) is much stricter. It should be presented as such, not compared head-to-head with "31/32".
- The closest public analogue to the project's multi-level net is SilvioBaratto: 4 levels of World 1, about 17.9M steps, greedy evaluation. A single net passing 8 levels (from worlds 1, 3, 4, 5, 6) at about 10M cumulative steps under stochastic evaluation compares favorably. The protocols differ, so this is a qualitative comparison only.
- Results from the curiosity papers are not comparable to extrinsic-reward PPO. They show what large batch (2048 envs) and long training can do with no reward at all.
- Anyone comparing to Kautenja-based results should state which gym-super-mario-bros version was used. The 2026 v9 reward (new-best-x only) differs from the classic v + c + d.

### Gaps
- I found no peer-reviewed paper reporting per-level pass rates on the 32 NES levels from pixels with extrinsic reward.
- The 2026 "Stack more levels" text I extracted does not state the total timesteps or the observation type (pixels vs tile grid).
- I could not check the Mario AI competition Learning-track rankings (primary PDFs not retrieved).
- LLM/VLM game benchmarks that include Mario (2024–2026) were not examined: they are not RL from pixels, so they are out of scope.

## 2. How many environment steps/frames per level; is anyone training ONE network across many levels; which levels are hard and why?

### Takeaway
Reported budgets are sparse and mostly anecdotal. Specific figures:
- 1-1 cleared greedily at about 0.8M steps (SB3 PPO).
- About 1.5M A3C "iterations" for curiosity on Level-1.
- "Under an hour" per level on GPUs (A3G, no step count).
- About 17.9M steps for a 4-level World-1 net.

One-net-many-levels attempts exist (dgriff777, SilvioBaratto, Burda's curiosity agent, the PCG study), but none reports rigorous pass rates across many NES levels. The hard levels named in sources:
- 4-4, 7-4 and 8-4: mazes that loop if the wrong path is taken. Only solved with position-based shaping, and 8-4 stayed unsolved in uvipen.
- 1-3: hard to tune.
- 1-2, 4-1 and 5-1: specific obstacles named in the yumouwei transfer failures.

### Cited Findings
- SilvioBaratto PPO (8 envs): "the deterministic policy first cleared 1-1 at 800k steps (10/10 eval episodes)", about 40 min on an Apple M4, single seed. The World-1 multi-level reference model used about 17.9M timesteps with 10 envs. Default runs are 10M timesteps. — [GitHub SilvioBaratto](https://github.com/SilvioBaratto/mario_rl_ppo)
- Pathak ICM: Level-1 from scratch for 1.5M iterations; Level-2 from scratch for 1.5M and 3.5M; Level-3 from scratch for 1.5M and 5.0M (Table 1). — [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)
- Burda curiosity: 128 parallel envs normally and 2048 for the large-scale Mario run, rollouts of length 128, lr 1e-4, and 6 PPO epochs for Mario scaling and generalization (3 epochs in the initial experiments). The budget is reported in gradient steps, not frames. — [arXiv 1808.04355](https://arxiv.org/abs/1808.04355)
- uvipen PPO defaults: 8 processes × 512 local steps = 4096 transitions per update. `num_global_steps` defaults to 5e6 but "the training loop never reads this value", so no per-level budget is documented. — [train.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/train.py)
- uvipen on 1-3: "I finally trained successfully with learning rate of 7e-5 after failed for 70 times." — [README](https://github.com/uvipen/Super-mario-bros-PPO-pytorch)
- dgriff777: "often under an hour" per level on 1–2 GPUs plus a 20-core CPU, with no step counts. Training modes are a single stage, the whole game (`SuperMarioBros-v0`), or a mix (one worker on a stage plus four on the whole game). The README claims one model plays all levels. — [GitHub dgriff777](https://github.com/dgriff777/SuperMarioRL)
- yumouwei: 10M steps per model (RAM grid, not pixels). The n_stack=2 model cleared 1-1 at 9.6M steps; the n_stack=1 model had not cleared it at 6.2M. — [GitHub yumouwei](https://github.com/yumouwei/super-mario-bros-reinforcement-learning)
- PCG study: "all pool sizes were trained for the same total number of timesteps". They attribute the killer persona's drop at 50k levels to each level being "visited less often". PPO episodes were sampled with "inverse-visit weighting, so less-visited levels are sampled more often". — [arXiv 2611.16175](https://arxiv.org/abs/2611.16175)
- Hard levels (mazes): 4-4, 7-4 and 8-4 are puzzle maps where a wrong path forces backtracking. 8-4 was still unsolved in uvipen. — [README](https://github.com/uvipen/Super-mario-bros-PPO-pytorch). dgriff777 calls 7-4 a path puzzle and replaces the game's correct-path sound with reward points. The agent "must still learn what path is required to get the reward with no hints". — [GitHub dgriff777](https://github.com/dgriff777/SuperMarioRL)
- Hard obstacles (transfer failures of a 1-1 model): 1-2 is "blocked by a slightly higher wall", 4-1 has a "wider pit", and on 5-1 the agent "attempted to stomp a Piranha Plant". — [GitHub yumouwei](https://github.com/yumouwei/super-mario-bros-reinforcement-learning)
- Visual shift between levels (day/night/underground) hurts transfer of curiosity features ([arXiv 1808.04355](https://arxiv.org/abs/1808.04355); [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)). Pathak notes Level-2 from scratch is harder because "learning the basic skills such as moving, jumping, and killing enemies from scratch is much more dangerous" there. — [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)

### Inferences
- The project's roughly 1.25M agent steps per level (10M for 8 levels) is in the same range as the only concrete public single-level number (about 0.8M steps to a greedy 1-1 clear). The project gets this budget per level while sharing one net and passing a stochastic test, which is a meaningful result.
- The literature supports the project's observation that adding a visually or mechanically new level (7-1) can drag down others. The PCG study shows per-level visit frequency matters under a fixed budget. Burda and Pathak show visual shifts (background color) break transfer.
- Maze castles (4-4, 7-4, 8-4) have only been solved with RAM-position shaping or sound-based hints at training time. Under the project rules (training-only shaping allowed), position-based wrong-path penalties like uvipen's are the documented route.

### Gaps
- I found no primary-source difficulty ranking for 2-1, 2-3, 5-2, 7-1 or 8-1 hazards (springboards, Cheep-Cheep bridges, Bullet Bills, Lakitu, long pits). The sources name only the maze castles, 1-2, 1-3, 4-1 and 5-1.
- I found no sources with frame budgets for a single network across more than 4 NES levels with measured success rates.
- dgriff777's all-levels claim gives no training procedure (stage sampling) or success rates.

## 3. Which Mario-specific tricks are used (action sets, frame skip, reward scaling, truncation, sticky actions, life loss, start states), and which are reported to matter?

### Takeaway
The de facto recipe (uvipen, then copied by SB3 projects):
- Input: SIMPLE_MOVEMENT (7 actions), skip 4 with a max-pool, 84x84 gray, stack 4.
- Reward: x-progress plus score/40, ±50 for flag/death, divided by 10.
- PPO: gamma 0.9, GAE λ=1.0, entropy 0.01, clip 0.2, 10 epochs, Huber value loss, grad-norm 0.5, lr around 1e-4. The learning rate is tuned per level and is called the main knob.

Tricks reported to matter:
- learning rate (uvipen)
- large batch / many envs (Burda)
- position-based wrong-path penalties on maze levels (uvipen)
- stall/no-progress cutoffs (SilvioBaratto)
- pretraining on an earlier level and then fine-tuning (Pathak, Burda)
- more distinct training levels with inverse-visit sampling (PCG study)

I found no Mario paper using sticky actions.

### Cited Findings
- uvipen hyperparameters: lr 1e-4, gamma 0.9, tau (GAE λ) 1.0, beta (entropy) 0.01, epsilon (clip) 0.2, batch_size 16, num_epochs 10, num_local_steps 512, num_processes 8, action_type "simple". Actions are sampled from a Categorical during rollouts. The value loss is `F.smooth_l1_loss` (Huber), with `clip_grad_norm_(…, 0.5)`. — [train.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/train.py)
- The uvipen README calls lr the main knob: "Normally I set learning rate as 1e-3, 1e-4 or 1e-5", with 7e-5 for 1-3. — [README](https://github.com/uvipen/Super-mario-bros-PPO-pytorch)
- uvipen reward wrapper: `reward += (info["score"] - self.curr_score) / 40.`; on done +50 if `flag_get` else −50; `return state, reward / 10.`. — [src/env.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/src/env.py)
- uvipen frames: gray, resized to 84x84, /255. Skip 4 with rewards summed over skipped frames, then a max over the frames in the second half of the skip, pushed into a 4-frame stack. — [src/env.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/src/env.py)
- uvipen maze shaping (training-time, RAM position):
  - **4-4:** `reward = -50; done = True` if `(x_pos <= 1500 and y_pos < 127)` or `(1588 <= x_pos < 2380 and y_pos >= 127)`.
  - **7-4:** `reward -= 50; done = True` when `506 <= x_pos <= 832 and y_pos > 127`, or when `x_pos < current_x - 500` (the maze teleported Mario back).
  - **8-4:** no special case, and it remained unsolved.

  — [src/env.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/src/env.py)
- dgriff777 reward: points only for "any new right point, further right than previously attained". There is a custom warp-zone penalty for some stage-2 levels in `environment.py`, and the 7-4 correct-path sound is replaced with reward points. — [GitHub dgriff777](https://github.com/dgriff777/SuperMarioRL)
- gym-super-mario-bros 9.x (2026) also made progress reward "new best position" only, matching dgriff777's approach. — [PyPI current](https://pypi.org/project/gym-super-mario-bros/)
- SilvioBaratto:
  - Random starts of 0–30 NOOP frames after reset.
  - "Stall cutoff: 150 agent steps without a new furthest x" and a 2000-step time limit.
  - Reward `(base + score_bonus + completion_bonus)/10` (score delta /40, +50 flag, −50 per life lost).
  - SB3 PPO: lr 1e-4, n_steps 512, batch 256, 10 epochs, gamma 0.9, gae_lambda 1.0, clip 0.2, ent 0.01, vf 0.5, max_grad_norm 0.5.
  - Custom CNN with 4×(32 filters, 3x3, stride 2), then FC 512.

  — [GitHub SilvioBaratto](https://github.com/SilvioBaratto/mario_rl_ppo)
- PCG study reward: progress via "16-tile segment checkpoints". Each segment pays once (w_seg = 1.0) and a win pays w_win = 5.0. This "avoids constantly pushing the policy rightward". — [arXiv 2611.16175](https://arxiv.org/abs/2611.16175)
- Burda, death handling: "we removed `done`", treating death as "just another transition" in an infinite-horizon setting. They "find that the agent avoids dying" anyway because death sends it back to familiar states. Frames were 84x84 gray, a 4-frame stack and "a standard frameskip wrapper that repeats each action 4 times". — [arXiv 1808.04355](https://arxiv.org/abs/1808.04355)
- Burda, batch size: 2048 parallel envs vs 128 "performs much better" (11 levels discovered). Larger batches reach "the same performance in less parameter updates, and also achieving better ultimate scores". — [arXiv 1808.04355](https://arxiv.org/abs/1808.04355)
- Pathak, action set and repeat: 14 actions. A long jump "needs to predict the same action up to 12 times in a row, introducing long-range dependencies". Action repeat was 6 in training, with no repeat at inference. — [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)
- Pretraining/curriculum: fine-tuning a Level-1 policy on Level-2 beat Level-2 from scratch, even when scratch got more iterations ([arXiv 1705.05363](https://arxiv.org/abs/1705.05363)). There was "strong transfer" 1-1 to 1-2 and weaker 1-1 to 1-3 ([arXiv 1808.04355](https://arxiv.org/abs/1808.04355)). In a discrete 1-1 reimplementation, the canonical segment ordering "converges fastest" and is "the only condition with zero catastrophic failures" ([arXiv 2606.29511](https://arxiv.org/abs/2606.29511)).
- Frame stack: n_stack 2 and 4 both cleared 1-1, and n_stack 1 got stuck before a brick tile (RAM-grid observations). — [GitHub yumouwei](https://github.com/yumouwei/super-mario-bros-reinforcement-learning)
- Action sets: SIMPLE_MOVEMENT is the uvipen default ([train.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/train.py)). The PyTorch tutorial uses 2 actions ([tutorial](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html)). The env default is the full 256-action NES pad, with RIGHT_ONLY / SIMPLE_MOVEMENT / COMPLEX_MOVEMENT provided ([GitHub Kautenja](https://github.com/Kautenja/gym-super-mario-bros)).
- Sticky actions as an evaluation-stochasticity device come from ALE work ("a form of stochasticity we call sticky actions"). — [Machado et al., arXiv 1709.06009](https://arxiv.org/abs/1709.06009)

### Inferences
- The project's choices (gamma 0.9, 7 actions, skip 4, 84x84x4, entropy 0.01) match the community recipe. Its extra tricks are not documented in any Mario source I found:
  - no-progress truncation (Silvio's 150-step stall cutoff is the nearest analogue)
  - removing x-reward while falling into a pit
  - restarts just before the last death point
  - failure-rate-based step allocation (the PCG study's inverse-visit sampling is the nearest analogue)

  These are legitimate novelties to highlight.
- Gamma 0.9 is the community default because uvipen used it. The project's finding that 2-1 needs 0.97 matches the 14-action Pathak remark about long action sequences: long-horizon obstacles need longer credit assignment. That remark is about action repeats, not discount, so the link is an inference.

### Gaps
- I found no ablation in any Mario source that measures the effect of reward scaling (/10), the max-pool in frame skip, the Huber value loss or the clip value.
- I found no Mario source using sticky actions in training or evaluation.
- I found no published ablation of life-loss handling on NES Mario with extrinsic reward. The gym single-stage envs give one life, so it is moot there.

## 4. Any reported numbers on pass rates under stochastic vs greedy action selection?

### Takeaway
I found only one direct comparison. SilvioBaratto's PPO cleared the whole of World 1 in 31/31 greedy runs (one per NOOP offset) but only 15/30 sampled runs. Most projects (uvipen, SilvioBaratto) evaluate with argmax. Pathak samples at inference. The 2026 PCG paper uses best-of-10 stochastic rollouts, which inflates per-level success relative to a single sampled rollout. The project's sampled 20-episode protocol is the harshest in this set.

### Cited Findings
- SilvioBaratto: "Greedy (deterministic) is the default", with 10 episodes per level and seed 42. "Stochastic: whole-game runs succeeded 15/30 times, versus 31/31 greedy NOOP offsets." — [GitHub SilvioBaratto](https://github.com/SilvioBaratto/mario_rl_ppo)
- uvipen: test.py uses `torch.argmax(policy)`, one episode, and stops at the first flag. Training rollouts are sampled from a Categorical. — [test.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/test.py), [train.py](https://github.com/uvipen/Super-mario-bros-PPO-pytorch/blob/master/train.py)
- Pathak 2017: "we sample the policy without any action repeat during inference". — [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)
- PCG study: "each level is counted as won if any of 10 stochastic rollouts reaches the goal". This "measures per-level capability under repeated attempts, not single-rollout success". In the separate five-life persona evaluation (Table V), PPO personas reach 98.5–99.5% win rates. — [arXiv 2611.16175](https://arxiv.org/abs/2611.16175)
- yumouwei notes predicted actions "still fluctuates a lot", especially when Mario is airborne, which suggests the policy has not converged. — [GitHub yumouwei](https://github.com/yumouwei/super-mario-bros-reinforcement-learning)

### Inferences
- The one data point (15/30 vs 31/31 over a 4-level run) suggests sampling can roughly halve multi-level clear rates relative to argmax. Per-level sampled rates in the project (>=0.8) can therefore look worse than published greedy numbers while reflecting a more robust policy. The report should state this explicitly, and could add a greedy-evaluation column for comparability with uvipen-style claims.
- A best-of-N criterion (PCG study) is the most lenient protocol. A pass rate of p per rollout gives 1-(1-p)^10, e.g. p = 0.3 gives about 0.97. Numbers from that paper should not be compared to single-rollout pass rates.

### Gaps
- I found no paper with a per-level greedy-vs-sampled table for NES Mario.
- I found no study of entropy annealing schedules versus stochastic evaluation pass rate on Mario.
