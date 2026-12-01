"""Tách gradient PPO của một mạng nhiều màn theo từng màn, tại một checkpoint. Không cập nhật trọng số.

Câu hỏi: dữ liệu của một màn (ví dụ 2-1) có kéo ngược các màn khác không, và nó góp bao nhiêu phần nhiễu.
Cách làm giống experiments/gradient_noise.py: chạy `--rollouts` đoạn thu bằng chính sách của checkpoint (môi trường
huấn luyện, mỗi môi trường một màn), tính GAE, chuẩn hóa lợi thế trên cả đoạn thu như lúc huấn luyện, rồi tại θ của
checkpoint tính gradient của mất mát trên riêng phần mẫu của từng màn, chia cho cỡ cả đoạn thu, nên
    G = Σ_l g_l   (gradient của cả đoạn thu là tổng gradient từng màn).
Qua R đoạn thu, với mỗi màn l:
  - tín hiệu |E g_l|^2 (ước lượng không chệch |trung bình|^2 - phương sai/R) và nhiễu tr Var(g_l);
  - phần nhiễu của cả đoạn thu do màn l gây ra: tr Var(g_l) / Σ_k tr Var(g_k) (các môi trường độc lập);
  - xung đột với các màn còn lại: tích vô hướng <E g_l, E g_rest> và cosin của hai trung bình. Tích âm nghĩa là một
    bước gradient theo dữ liệu của màn l làm mất mát của các màn khác tăng (theo xấp xỉ bậc một).

    python experiments/level_gradients.py --ckpt runs/8-levels/from-scratch-10m/checkpoints/step_009003008.pt \
        --rollouts 6 --out runs/8-levels/from-scratch-10m/eval/level-gradients/step_009003008.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--rollouts", type=int, default=6)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default=None, help="tệp JSON kết quả")
    args = p.parse_args()

    import torch
    from mario_ppo.model import ActorCritic
    from mario_ppo.ppo import compute_gae
    from mario_ppo.train_joint import _make_vec_env, assign_levels
    from mario_ppo.wrappers import ACTION_SETS

    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    a = cfg["algo"]
    levels = cfg.get("levels") or [cfg["level"]]
    N, T = a["num_envs"], a["num_steps"]
    env_levels = assign_levels(levels, N)
    env_cfg = dict(cfg["env"], gamma=a["gamma"])
    step = ck["global_step"]
    ent = a["ent_coef"]
    if a.get("ent_coef_final") is not None:
        ent = a["ent_coef"] + (a["ent_coef_final"] - a["ent_coef"]) * min(1.0, step / a["total_steps"])

    model = ActorCritic(len(ACTION_SETS[cfg["env"]["actions"]]), in_channels=cfg["env"]["frame_stack"],
                        **cfg.get("model", {}))
    model.load_state_dict(ck["model"])
    params = list(model.parameters())

    def flat_grad(loss, retain=False):
        grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain)
        return torch.cat([(g if g is not None else torch.zeros_like(q)).reshape(-1) for g, q in zip(grads, params)])

    envs = _make_vec_env(env_cfg, env_levels, args.seed)
    obs_shape = envs.single_observation_space.shape
    b_obs = torch.zeros((T, N, *obs_shape), dtype=torch.uint8)
    b_act = torch.zeros((T, N), dtype=torch.long)
    b_val, b_rew, b_term, b_trunc, b_final = (torch.zeros((T, N)) for _ in range(5))

    names = sorted(set(env_levels), key=env_levels.index)
    cols = {l: [i for i, e in enumerate(env_levels) if e == l] for l in names}
    rec = {k: {l: [] for l in names} for k in ("policy", "total")}
    adv_sd = {l: [] for l in names}
    flags = {l: [] for l in names}
    t0 = time.perf_counter()
    try:
        obs, _ = envs.reset(seed=args.seed)
        obs = torch.as_tensor(obs)
        model.eval()
        for r in range(args.rollouts):
            b_final.zero_()
            for t in range(T):
                action, _, value = model.act(obs)
                next_obs, reward, term, trunc, info = envs.step(action.numpy())
                b_obs[t], b_act[t], b_val[t] = obs, action, value
                b_rew[t] = torch.as_tensor(reward, dtype=torch.float32)
                b_term[t] = torch.as_tensor(term, dtype=torch.float32)
                b_trunc[t] = torch.as_tensor(np.logical_and(trunc, ~term), dtype=torch.float32)
                done = np.logical_or(term, trunc)
                if done.any():
                    fin = info["final_info"]
                    for i in np.flatnonzero(done):
                        flags[env_levels[i]].append(bool(fin["flag_get"][i]))
                    cut = np.flatnonzero(np.logical_and(trunc, ~term))
                    if len(cut):
                        final_obs = torch.as_tensor(np.stack([info["final_obs"][i] for i in cut]))
                        _, _, v_fin = model.act(final_obs)
                        b_final[t, cut] = v_fin
                obs = torch.as_tensor(next_obs)
            _, _, last_value = model.act(obs)
            adv, ret = compute_gae(b_rew, b_val, b_term, b_trunc, b_final, last_value, a["gamma"], a["gae_lambda"])
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)   # chuẩn hóa chung, như lúc huấn luyện
            for l in names:
                c = cols[l]
                o = b_obs[:, c].reshape(-1, *obs_shape)
                ac, ad, rt = b_act[:, c].reshape(-1), adv[:, c].reshape(-1), ret[:, c].reshape(-1)
                adv_sd[l].append(float(ad.std(unbiased=False)))
                gp_sum, gt_sum = 0.0, 0.0
                for idx in torch.tensor_split(torch.arange(len(ac)), 4):
                    logits, values = model(o[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    logp = dist.log_prob(ac[idx])
                    ratio = torch.exp(logp - logp.detach())
                    # Tổng (không phải trung bình) rồi chia cho cỡ cả đoạn thu, để Σ_l g_l = G.
                    pol = -(ratio * ad[idx]).sum() / (T * N)
                    tot = pol + (a["vf_coef"] * ((values - rt[idx]) ** 2).sum()
                                 - ent * dist.entropy().sum()) / (T * N)
                    gp_sum = gp_sum + flat_grad(pol, retain=True)
                    gt_sum = gt_sum + flat_grad(tot)
                rec["policy"][l].append(gp_sum.numpy())
                rec["total"][l].append(gt_sum.numpy())
            print(f"rollout {r + 1}/{args.rollouts} done, {time.perf_counter() - t0:.0f}s", flush=True)
    finally:
        envs.close()

    R = args.rollouts
    out = {"ckpt": str(args.ckpt), "global_step": step, "levels": names, "rollouts": R, "batch": T * N,
           "train_flag_rate": {l: (float(np.mean(flags[l])) if flags[l] else None) for l in names},
           "episodes": {l: len(flags[l]) for l in names},
           "adv_std_after_global_norm": {l: float(np.mean(adv_sd[l])) for l in names}}
    for k in ("policy", "total"):
        g = {l: np.stack(rec[k][l]) for l in names}                       # (R, P)
        mean = {l: g[l].mean(axis=0) for l in names}
        var = {l: float(((g[l] - mean[l]) ** 2).sum() / (R - 1)) for l in names}
        sig = {l: float((mean[l] ** 2).sum() - var[l] / R) for l in names}
        tot_mean = sum(mean.values())
        tot_var = sum(var.values())
        res = {}
        for l in names:
            rest_mean = tot_mean - mean[l]
            # <E g_l, E g_rest>: trừ phần chệch thì không cần, vì g_l và g_rest đến từ các môi trường độc lập.
            dot = float(mean[l] @ rest_mean)
            res[l] = {
                "signal_sq": sig[l], "noise_trace": var[l],
                "noise_share": var[l] / tot_var,
                "signal_share_of_sum": sig[l] / sum(max(s, 0) for s in sig.values()),
                "dot_with_rest": dot,
                "cos_with_rest": dot / (np.linalg.norm(mean[l]) * np.linalg.norm(rest_mean)),
                "dot_with_rest_over_rest_sq": dot / float(rest_mean @ rest_mean),
            }
        # Cosin từng cặp giữa các trung bình (ma trận nhỏ, để xem màn nào đẩy ngược màn nào).
        pair = {l: {m: float(mean[l] @ mean[m] / (np.linalg.norm(mean[l]) * np.linalg.norm(mean[m])))
                    for m in names} for l in names}
        out[k] = {"per_level": res, "pair_cos": pair, "total_signal_sq": float(tot_mean @ tot_mean - tot_var / R),
                  "total_noise_trace": tot_var}
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
