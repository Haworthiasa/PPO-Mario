"""Chẩn đoán (không huấn luyện): lượt hỏng khi lấy mẫu là do lấy mẫu hay do kỹ năng của mạng.

    python experiments/sampling_errors.py --ckpt <ckpt> --level 2-3 --episodes 100 --seed 7 --out-dir <thư mục>

1. Chạy --episodes lượt lấy mẫu như `evaluate.py` (NOOP 0..30 bốc từ --seed, torch.manual_seed(--seed), reset với
   seed + i), ghi chuỗi hành động và, ở mỗi bước, xác suất của hành động đã chọn, của hành động xác suất cao nhất và
   entropy.
2. Với mỗi lượt hỏng: phát lại đúng chuỗi hành động tới K bước trước bước cuối (trình giả lập tất định; có kiểm bằng
   cách phát lại cả lượt), rồi đi tiếp bằng cách luôn chọn hành động xác suất cao nhất. Lượt được "cứu ở K" nếu đi
   tiếp như vậy vượt x chết thêm 128 hoặc chạm cờ: kỹ năng có trong mạng, các lựa chọn lấy mẫu trong K bước cuối làm
   hỏng. Nếu không cứu được ở K nào thì chỗ hỏng nằm trong chính sách (hoặc trước đó hơn K bước).
3. Thêm 31 lượt luôn chọn xác suất cao nhất (NOOP 0..30) để so.

Tệp ghi ra: errors.json (từng lượt hỏng), summary.txt.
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

KS = (4, 8, 16, 24, 32, 48, 64)


def policy(model, obs):
    with torch.no_grad():
        logits, _ = model(torch.as_tensor(np.asarray(obs)[None]))
    return torch.softmax(logits[0], -1).numpy()


def start(env, seed, noop):
    obs, info = env.reset(seed=seed)
    for _ in range(noop):
        obs, _, term, trunc, info = env.step(NOOP)
        if term or trunc:
            return obs, info, True
    return obs, info, False


def sampled_episode(model, env, seed, noop, max_steps):
    obs, info, done = start(env, seed, noop)
    acts, trace = [], []
    while not done and len(acts) < max_steps:
        p = policy(model, obs)
        a = int(torch.distributions.Categorical(probs=torch.as_tensor(p)).sample())
        trace.append((int(info.get("x_pos", 0)), float(p[a]), float(p.max()), int(p.argmax()),
                      float(-(p * np.log(p + 1e-12)).sum()), a))
        obs, _, term, trunc, info = env.step(a)
        acts.append(a)
        done = term or trunc
    return acts, trace, info, done


def replay_then_greedy(model, env, seed, noop, prefix, max_steps):
    obs, info, done = start(env, seed, noop)
    for a in prefix:
        if done:
            break
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    x_start, steps = int(info.get("x_pos", 0)), len(prefix)
    while not done and steps < max_steps:
        obs, _, term, trunc, info = env.step(int(policy(model, obs).argmax()))
        done, steps = term or trunc, steps + 1
    return x_start, int(info.get("x_pos", 0)), cause_of(env, info, done)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--level", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    model, ck = load_model(args.ckpt)
    model.eval()
    env = make_env(args.level, **dict(ck["config"]["env"], eval_mode=True))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    noops = [int(n) for n in rng.integers(0, 31, size=args.episodes)]
    torch.manual_seed(args.seed)
    errors, flags = [], 0
    bins = {}    # x // 64 -> [số bước, tổng (1 - p_max), số bước lệch khỏi xác suất cao nhất, tổng entropy]
    swaps = {}   # "xác suất cao nhất->đã chọn" -> số bước, mọi lượt
    try:
        for i, n in enumerate(noops):
            acts, trace, info, done = sampled_episode(model, env, args.seed + i, n, args.max_steps)
            cause = cause_of(env, info, done)
            for x, _, pmax, amax, ent, a in trace:
                b = bins.setdefault(x // 64, [0, 0.0, 0, 0.0])
                b[0] += 1; b[1] += 1 - pmax; b[2] += a != amax; b[3] += ent
                if a != amax:
                    swaps[f"{amax}->{a}"] = swaps.get(f"{amax}->{a}", 0) + 1
            if cause == "flag":
                flags += 1
                continue
            x_dead = int(info.get("x_pos", 0))
            check = replay_then_greedy(model, env, args.seed + i, n, acts, args.max_steps)[1]
            row = {"episode": i, "noop": n, "x_dead": x_dead, "cause": cause, "steps": len(acts),
                   "replay_ok": check == x_dead, "rescue": {}}
            for k in KS:
                if k >= len(acts):
                    continue
                x0, x1, c1 = replay_then_greedy(model, env, args.seed + i, n, acts[:-k], args.max_steps)
                row["rescue"][k] = {"x_start": x0, "x_end": x1, "cause": c1, "ok": c1 == "flag" or x1 >= x_dead + 128}
            last = trace[-32:]
            row["last32"] = [{"x": t[0], "p_chosen": round(t[1], 3), "p_max": round(t[2], 3), "action": t[5],
                              "argmax": t[3], "off_argmax": t[5] != t[3], "entropy": round(t[4], 3)}
                             for t in last]
            row["actions"] = acts
            errors.append(row)
            (out / "errors.json").write_text(json.dumps(errors), encoding="utf-8")
            print(f"episode {i}: {cause}@{x_dead}, rescued at "
                  f"{[k for k, r in row['rescue'].items() if r['ok']]}", flush=True)
        greedy = []
        for n in range(31):
            _, x1, c1 = replay_then_greedy(model, env, args.seed, n, [], args.max_steps)
            greedy.append((n, c1, x1))
    finally:
        env.close()

    rescued_any = [e for e in errors if any(r["ok"] for r in e["rescue"].values())]
    lines = [f"=== {args.level}, {args.ckpt}: {args.episodes} lượt lấy mẫu, seed {args.seed} ===",
             f"chạm cờ khi lấy mẫu: {flags}/{args.episodes}; hỏng {len(errors)}; phát lại khớp: "
             f"{sum(e['replay_ok'] for e in errors)}/{len(errors)}",
             f"cứu được bằng cách chọn xác suất cao nhất từ một trong K = {KS} bước trước khi chết: "
             f"{len(rescued_any)}/{len(errors)}"]
    for k in KS:
        lines.append(f"  K = {k:2d}: cứu {sum(e['rescue'].get(k, {}).get('ok', False) for e in errors)}/{len(errors)}")
    g = sum(c == "flag" for _, c, _ in greedy)
    lines.append(f"luôn chọn xác suất cao nhất (NOOP 0..30): chạm cờ {g}/31; hỏng: "
                 + ", ".join(f"NOOP {n} {c}@{x}" for n, c, x in greedy if c != "flag"))
    lines.append("từng lượt hỏng: x chết, lý do, K cứu được, số bước lệch khỏi xác suất cao nhất trong 32 bước cuối, "
                 "xác suất nhỏ nhất của hành động đã chọn")
    for e in errors:
        offs = [t for t in e["last32"] if t["off_argmax"]]
        lines.append(f"  x {e['x_dead']:4d} {e['cause']:5s} cứu ở {[k for k, r in e['rescue'].items() if r['ok']]} "
                     f"lệch {len(offs)} lần, p nhỏ nhất {min((t['p_chosen'] for t in offs), default=1.0):.2f}")
    lines.append("theo x (mọi lượt lấy mẫu): x | số bước | xác suất lệch trung bình (1 - p_max) | tỉ lệ bước lệch | entropy")
    for k in sorted(bins):
        nb, q, off, ent = bins[k]
        lines.append(f"  {64 * k:4d} | {nb:5d} | {q / nb:.3f} | {off / nb:.3f} | {ent / nb:.2f}")
    lines.append("bước lệch theo cặp (xác suất cao nhất->đã chọn; 0 NOOP, 1 phải, 2 phải+A, 3 phải+B, 4 phải+A+B, 5 A, "
                 "6 trái): " + ", ".join(f"{k} {v}" for k, v in sorted(swaps.items(), key=lambda kv: -kv[1])))
    (out / "bins.json").write_text(json.dumps({"bins": bins, "swaps": swaps}), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
