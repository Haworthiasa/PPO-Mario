"""Chẩn đoán (không huấn luyện): ở hố x 2498–2546 của 2-3, phần thưởng có phân biệt cú nhảy qua với cú rơi không.

    python experiments/pit_returns.py --ckpt <ckpt> --prefixes 8 --rollouts 40 --out <tệp json>

1. Lấy --prefixes điểm rẽ nhánh: chạy lượt lấy mẫu từ đầu màn (NOOP 0..30), dừng khi Mario đứng trên cầu thấp ở
   x 2400–2470 (RAM 0x001D = 0), ghi chuỗi hành động tới đó.
2. Từ mỗi điểm rẽ (phát lại đúng chuỗi hành động; trình giả lập tất định), chạy --rollouts lượt tiếp, lấy mẫu từ
   chính sách, tối đa --horizon bước. "Qua" nếu x ≥ 2620; "rơi" nếu chết vì rơi hố trước đó; "địch" nếu chết vì
   chạm địch trước đó.
3. Với từng lượt tiếp, tính tổng thưởng chiết khấu từ điểm rẽ với γ 0,90 / 0,95 / 0,97, có và không có phần trừ của
   `pit_fall_claw` (trừ lại thưởng x của quãng đi được kể từ lần cuối đứng trên nền, ở bước chết, như
   wrappers.PitFallClaw). Thưởng lấy đúng từ môi trường chấm (trọng số của checkpoint, không chuẩn hóa).
4. Mỗi biến thể: hiệu trung bình G(qua) − G(rơi) trong cùng điểm rẽ, chia cho độ lệch chuẩn gộp của G (độ lớn hiệu
   ứng d). d lớn thì thưởng tách rõ hai kết cục; d nhỏ thì PPO khó học được khác biệt.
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

FLOAT_STATE = 0x001D
X_SCALE = 5 / 150          # hệ số của thành phần x trong mo-supermario (wrappers.PitFallClaw.scale)
GAMMAS = (0.90, 0.95, 0.97)


def act(model, obs):
    with torch.no_grad():
        logits, _ = model(torch.as_tensor(np.asarray(obs)[None]))
    return int(torch.distributions.Categorical(logits=logits[0]).sample())


def start(env, seed, noop, prefix):
    obs, info = env.reset(seed=seed)
    for _ in range(noop):
        obs, _, term, trunc, info = env.step(NOOP)
    for a in prefix:
        obs, _, term, trunc, info = env.step(a)
    return obs, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prefixes", type=int, default=8)
    ap.add_argument("--rollouts", type=int, default=40)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    model, ck = load_model(args.ckpt)
    model.eval()
    env_cfg = ck["config"]["env"]
    w_x = float(env_cfg["weights"][0])
    env = make_env("2-3", **dict(env_cfg, eval_mode=True))
    ram = env.unwrapped.ram
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    targets = [2400, 2430, 2460]
    prefixes, tries = [], 0
    try:
        while len(prefixes) < args.prefixes and tries < 200:
            seed, noop, target = args.seed + tries, int(rng.integers(0, 31)), targets[len(prefixes) % 3]
            tries += 1
            obs, info = start(env, seed, noop, [])
            acts, done = [], False
            while not done and len(acts) < 3000:
                a = act(model, obs)
                obs, _, term, trunc, info = env.step(a)
                acts.append(a)
                done = term or trunc
                x = int(info.get("x_pos", 0))
                if x >= target and x <= 2470 and int(ram[FLOAT_STATE]) == 0:
                    prefixes.append({"seed": seed, "noop": noop, "actions": acts, "x": x})
                    break
                if x > 2470:
                    break
        rows = []
        for k, p in enumerate(prefixes):
            for j in range(args.rollouts):
                obs, info = start(env, p["seed"], p["noop"], p["actions"])
                torch.manual_seed(100_000 + 1000 * k + j)
                x_ground, rew, xs, outcome, done = p["x"], [], [], "open", False
                for t in range(args.horizon):
                    obs, r, term, trunc, info = env.step(act(model, obs))
                    x = int(info.get("x_pos", 0))
                    rew.append(float(r)); xs.append(x)
                    claw = 0.0
                    done = term or trunc
                    if int(ram[FLOAT_STATE]) == 0:   # như PitFallClaw: cập nhật trước, chết khi đứng trên nền thì không trừ
                        x_ground = x
                    if done and not info.get("flag_get", False) and x > x_ground:
                        claw = (x - x_ground) * X_SCALE * w_x
                    if outcome == "open" and x >= 2620:
                        outcome = "pass"
                    if done:
                        c = cause_of(env, info, True)
                        if outcome == "open":
                            outcome = {"pit": "fall", "enemy": "enemy"}.get(c, c)
                        break
                rows.append({"prefix": k, "outcome": outcome if outcome != "open" else "open", "rewards": rew,
                             "claw": claw, "x_end": xs[-1], "steps": len(rew)})
            print(f"prefix {k} (x {p['x']}): " + ", ".join(
                f"{o} {sum(r['outcome'] == o for r in rows if r['prefix'] == k)}" for o in ("pass", "fall", "enemy", "open")),
                flush=True)
    finally:
        env.close()

    def ret(r, g, claw):
        rw = list(r["rewards"])
        if claw and r["claw"]:
            rw[-1] -= r["claw"]
        return float(sum(g ** t * x for t, x in enumerate(rw)))

    lines = [f"{len(prefixes)} điểm rẽ, {args.rollouts} lượt tiếp mỗi điểm, tầm {args.horizon} bước; kết cục: " + ", ".join(
        f"{o} {sum(r['outcome'] == o for r in rows)}" for o in ("pass", "fall", "enemy", "open"))]
    falls = [r for r in rows if r["outcome"] == "fall"]
    if falls:
        lines.append(f"quãng trôi khi rơi (x chết − x rời nền cuối): trung bình {np.mean([r['claw'] / X_SCALE / w_x for r in falls]):.0f} px, "
                     f"thưởng x của quãng đó {np.mean([r['claw'] for r in falls]):.2f}")
    lines.append("γ | claw | G qua (tb) | G rơi (tb) | hiệu trong cùng điểm rẽ | độ lệch chuẩn gộp | d")
    summary = []
    for g in GAMMAS:
        for claw in (False, True):
            diffs, wts, resid = [], [], []
            gp, gf = [], []
            for k in range(len(prefixes)):
                P = [ret(r, g, claw) for r in rows if r["prefix"] == k and r["outcome"] == "pass"]
                F = [ret(r, g, claw) for r in rows if r["prefix"] == k and r["outcome"] == "fall"]
                gp += P; gf += F
                if P and F:
                    diffs.append(np.mean(P) - np.mean(F)); wts.append(len(P) * len(F) / (len(P) + len(F)))
                    resid += list(np.array(P) - np.mean(P)) + list(np.array(F) - np.mean(F))
            if not diffs:
                continue
            gap = float(np.average(diffs, weights=wts)); sd = float(np.std(resid)) if resid else float("nan")
            summary.append({"gamma": g, "claw": claw, "gap": gap, "sd": sd, "d": gap / sd if sd else float("nan"),
                            "mean_pass": float(np.mean(gp)), "mean_fall": float(np.mean(gf))})
            lines.append(f"{g:.2f} | {'có' if claw else 'không'} | {np.mean(gp):6.2f} | {np.mean(gf):6.2f} | {gap:6.2f} | {sd:5.2f} | {gap / sd:5.2f}")
    Path(args.out).write_text(json.dumps({"prefixes": [{k: v for k, v in p.items() if k != "actions"} for p in prefixes],
                                          "summary": summary, "rows": rows}), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
