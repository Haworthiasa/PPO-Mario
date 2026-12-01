"""Chẩn đoán (không huấn luyện): mạng chết ở một vùng vì *không biết cách qua* hay vì *lấy mẫu xui*?

    python experiments/more_levels_analysis/policy_profile.py --ckpt <ckpt> --level 5-2 --episodes 100 --seed 7 \
        --out runs/more-levels/nine-from-scratch/eval/profile/5-2-seed7.json

Bước 1 lặp lại đúng các lượt của mario_ppo.evaluate (cùng số bước NOOP, cùng seed, cùng cách lấy mẫu: lấy logits rồi
Categorical.sample(), tiêu hao bộ sinh số ngẫu nhiên y như model.act), nên x cuối của từng lượt trùng tệp JSON của
evaluate.py. Mỗi bước ghi: x, entropy của chính sách, xác suất của hành động mạnh nhất, hành động lấy mẫu có phải hành
động mạnh nhất không.

Bước 2, với mỗi lượt không chạm cờ (chết lúc T bước), và mỗi k trong --rescue: chơi lại đúng các hành động đã ghi tới
bước T − k (trình giả lập tất định nên trạng thái trùng), rồi
    greedy   từ đó luôn chọn hành động mạnh nhất: lượt có qua được chỗ chết cũ (x cuối > x chết + 64) / chạm cờ không;
    resample từ đó lấy mẫu lại với --resample lượt mới (bộ sinh số khác): tỉ lệ qua được chỗ chết cũ.
Nếu greedy qua mà lượt gốc chết, chỗ chết đó do lấy mẫu; nếu greedy cũng chết, mạng chưa biết cách qua từ trạng thái đó.

Đây là số liệu chẩn đoán: mạng vẫn chỉ nhận khung hình, không gì ở đây được dùng để huấn luyện; evaluate.py không đổi.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import NOOP, load_model

PASS_MARGIN = 64


def policy(model, obs):
    with torch.no_grad():
        logits, _ = model(torch.as_tensor(np.asarray(obs)[None]))
    dist = torch.distributions.Categorical(logits=logits)
    return dist, logits[0]


def reset(env, seed, i, n):
    obs, info = env.reset(seed=seed + i)
    for _ in range(n):
        obs, _, term, trunc, info = env.step(NOOP)
        if term or trunc:
            return obs, info, True
    return obs, info, False


def play(env, model, obs, info, done, steps, max_steps, mode, gen=None):
    """Chơi tiếp tới hết lượt. mode 'greedy' hoặc 'sample' (gen: torch.Generator riêng)."""
    while not done and steps < max_steps:
        dist, logits = policy(model, obs)
        if mode == "greedy":
            a = int(torch.argmax(logits))
        else:
            a = int(torch.multinomial(dist.probs[0], 1, generator=gen))
        obs, _, term, trunc, info = env.step(a)
        done, steps = term or trunc, steps + 1
    return info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--rescue", type=int, nargs="*", default=[4, 12, 24, 48])
    p.add_argument("--resample", type=int, default=5)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    model, ck = load_model(args.ckpt)
    model.eval()
    rng = np.random.default_rng(args.seed)
    noops = [int(n) for n in rng.integers(0, 31, size=args.episodes)]
    env = make_env(args.level, **dict(ck["config"]["env"], eval_mode=True))
    torch.manual_seed(args.seed)
    episodes = []
    try:
        for i, n in enumerate(noops):
            obs, info, done = reset(env, args.seed, i, n)
            steps, acts, trace = 0, [], []
            while not done and steps < args.max_steps:
                dist, logits = policy(model, obs)
                a = int(dist.sample())
                probs = dist.probs[0]
                trace.append((int(info.get("x_pos", 0)), float(dist.entropy()), float(probs.max()),
                              int(a == int(torch.argmax(logits)))))
                obs, _, term, trunc, info = env.step(a)
                acts.append(a)
                done, steps = term or trunc, steps + 1
            episodes.append({"episode": i, "noop": n, "x_end": int(info.get("x_pos", 0)),
                             "flag": bool(info.get("flag_get", False)), "steps": steps, "actions": acts,
                             "trace": trace})
        # bước 2: cứu từ T - k
        gen = torch.Generator().manual_seed(12345)
        for e in episodes:
            if e["flag"]:
                continue
            e["rescue"] = {}
            T, x_dead = e["steps"], e["x_end"]
            for k in args.rescue:
                if k >= T:
                    continue
                res = {}
                for mode, reps in (("greedy", 1), ("sample", args.resample)):
                    outs = []
                    for _ in range(reps):
                        obs, info, done = reset(env, args.seed, e["episode"], e["noop"])
                        for a in e["actions"][: T - k]:
                            obs, _, term, trunc, info = env.step(a)
                            done = term or trunc
                        info = play(env, model, obs, info, done, T - k, args.max_steps, mode, gen)
                        outs.append((int(info.get("x_pos", 0)), bool(info.get("flag_get", False))))
                    res[mode] = {"passed": sum(x > x_dead + PASS_MARGIN or f for x, f in outs) / reps,
                                 "flag": sum(f for _, f in outs) / reps, "x": [x for x, _ in outs]}
                e["rescue"][str(k)] = res
    finally:
        env.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"ckpt": args.ckpt, "level": args.level, "seed": args.seed, "episodes": episodes}))
    flags = sum(e["flag"] for e in episodes)
    print(f"{args.level} {args.ckpt} seed {args.seed}: {flags}/{len(episodes)} chạm cờ")


if __name__ == "__main__":
    main()
