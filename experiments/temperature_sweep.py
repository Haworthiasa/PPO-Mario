"""Chẩn đoán (không huấn luyện, không dùng để nộp): mạng sẽ chạm cờ bao nhiêu nếu chính sách sắc hơn.

    python experiments/temperature_sweep.py --ckpt <ckpt> --level 2-3 --temp 0.5 --episodes 100 --seed 7 --out <tệp.json>

Chạy như `evaluate.py` (NOOP 0..30 bốc từ --seed, torch.manual_seed(--seed), reset với seed + i), nhưng lấy mẫu từ
p^(1/T) đã chuẩn hóa thay vì p. T = 1 là đúng cách đề chấm. Lệnh chấm của đề luôn lấy mẫu với T = 1, nên con số ở
T < 1 chỉ là mức trần nếu huấn luyện làm chính sách sắc được như vậy. Ghi thêm entropy của p^(1/T) trên các trạng
thái đã đi qua, để chọn mức entropy cần nhắm khi huấn luyện.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.death_look import cause_of
from mario_ppo.env import make_env
from mario_ppo.evaluate import NOOP, load_model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--level", required=True)
    ap.add_argument("--temp", type=float, required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    model, ck = load_model(args.ckpt)
    model.eval()
    env = make_env(args.level, **dict(ck["config"]["env"], eval_mode=True))
    rng = np.random.default_rng(args.seed)
    noops = [int(n) for n in rng.integers(0, 31, size=args.episodes)]
    torch.manual_seed(args.seed)
    rows, ent_sum, ent1_sum, off_sum, n_steps = [], 0.0, 0.0, 0.0, 0
    try:
        for i, n in enumerate(noops):
            obs, info = env.reset(seed=args.seed + i)
            done = False
            for _ in range(n):
                obs, _, term, trunc, info = env.step(NOOP)
                if term or trunc:
                    done = True
                    break
            steps = 0
            while not done and steps < args.max_steps:
                with torch.no_grad():
                    logits, _ = model(torch.as_tensor(np.asarray(obs)[None]))
                p1 = torch.softmax(logits[0], -1)
                p = torch.softmax(logits[0] / args.temp, -1)
                a = int(torch.distributions.Categorical(probs=p).sample())
                ent_sum += float(-(p * torch.log(p + 1e-12)).sum())
                ent1_sum += float(-(p1 * torch.log(p1 + 1e-12)).sum())
                off_sum += 1.0 - float(p.max())
                n_steps += 1
                obs, _, term, trunc, info = env.step(a)
                done, steps = term or trunc, steps + 1
            rows.append({"episode": i, "noop": n, "x": int(info.get("x_pos", 0)), "cause": cause_of(env, info, done)})
    finally:
        env.close()
    flags = sum(r["cause"] == "flag" for r in rows)
    out = {"ckpt": args.ckpt, "level": args.level, "temp": args.temp, "seed": args.seed, "episodes": args.episodes,
           "flags": flags, "entropy_tempered": ent_sum / n_steps, "entropy_t1": ent1_sum / n_steps,
           "off_argmax_prob": off_sum / n_steps, "fails": sorted(r["x"] for r in rows if r["cause"] != "flag"),
           "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"T={args.temp} {args.level}: flags {flags}/{args.episodes}, entropy {out['entropy_tempered']:.3f} "
          f"(T=1 on same states {out['entropy_t1']:.3f}), off-argmax {out['off_argmax_prob']:.3f}, "
          f"fails at {out['fails']}", flush=True)


if __name__ == "__main__":
    main()
