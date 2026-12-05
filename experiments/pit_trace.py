"""Chẩn đoán (không huấn luyện): ghi tốc độ và vị trí của Mario ở cú nhảy lên bục cao của 2-3, theo đúng lượt chấm.

    python experiments/pit_trace.py --ckpt <ckpt> --seed 7 --episodes 100 --out <tệp.json>

Chạy y như `evaluate.py` (NOOP 0..30 bốc từ --seed, torch.manual_seed(--seed), reset với seed + i, model.act), nên kết
quả từng lượt trùng lần chấm 100 lượt cùng seed. Ở mỗi bước có x trong [--x-from, --x-to], ghi x, tốc độ ngang (RAM
0x0057, có dấu; chạy tối đa 40, đi bộ tối đa 24), trạng thái bay (RAM 0x001D, 0 là đứng trên nền), y trên màn hình (RAM
0x00CE), hành động và xác suất của nó. RAM chỉ đọc để chẩn đoán; mạng vẫn chỉ nhận khung hình.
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
    ap.add_argument("--level", default="2-3")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--x-from", type=int, default=1700)
    ap.add_argument("--x-to", type=int, default=2700)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    model, ck = load_model(a.ckpt)
    model.eval()
    env = make_env(a.level, **dict(ck["config"]["env"], eval_mode=True))
    rng = np.random.default_rng(a.seed)
    noops = [int(n) for n in rng.integers(0, 31, size=a.episodes)]
    torch.manual_seed(a.seed)
    eps = []
    try:
        for i, n in enumerate(noops):
            obs, info = env.reset(seed=a.seed + i)
            done, steps, trace = False, 0, []
            for _ in range(n):
                obs, _, term, trunc, info = env.step(NOOP)
                if term or trunc:
                    done = True
                    break
            while not done and steps < a.max_steps:
                action, logp, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
                x = int(info.get("x_pos", 0))
                if a.x_from <= x <= a.x_to:
                    ram = env.unwrapped.ram
                    trace.append({"t": steps, "x": x, "v": int(np.int8(ram[0x57])), "air": int(ram[0x1D]),
                                  "y": int(ram[0xCE]), "a": int(action), "p": round(float(torch.exp(logp)), 3)})
                obs, _, term, trunc, info = env.step(int(action))
                done, steps = term or trunc, steps + 1
            eps.append({"episode": i, "noop": n, "x": int(info.get("x_pos", 0)), "cause": cause_of(env, info, done),
                        "trace": trace})
    finally:
        env.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"ckpt": a.ckpt, "seed": a.seed, "episodes": eps}), encoding="utf-8")
    flags = sum(e["cause"] == "flag" for e in eps)
    print(f"seed {a.seed}: chạm cờ {flags}/{a.episodes}; hỏng ở " + str(sorted(e["x"] for e in eps if e["cause"] != "flag")),
          flush=True)


if __name__ == "__main__":
    main()
