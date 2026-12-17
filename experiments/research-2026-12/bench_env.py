"""Đo tốc độ riêng trình giả lập (không mạng, không huấn luyện): số bước tác tử mỗi giây theo số môi trường song song
và theo kích thước ảnh, dùng đúng vector env của train_joint (AsyncVectorEnv, forkserver, hành động ngẫu nhiên).

    python research/bench_env.py --out runs/research/bench/env.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mario_ppo.train_joint import _make_vec_env  # noqa: E402

BASE = dict(actions="simple", frame_skip=4, frame_stack=4, size=84, weights=[1.0, 1.0, 2.0, 0.0, 0.0],
            noop_max=30, normalize_reward=False, max_no_progress_steps=200, flag_bonus=2.0)


def bench(n, size=84, seconds=15.0, warm=2.0):
    cfg = dict(BASE, size=size)
    envs = _make_vec_env(cfg, ["1-1"] * n, seed=0)
    envs.reset(seed=0)
    rng = np.random.default_rng(0)
    t_end, steps, t0 = None, 0, time.perf_counter()
    while True:
        envs.step(rng.integers(0, envs.single_action_space.n, size=n))
        now = time.perf_counter()
        if t_end is None and now - t0 >= warm:
            t_start, steps, t_end = now, 0, now + seconds
            continue
        if t_end is not None:
            steps += n
            if now >= t_end:
                break
    rate = steps / (time.perf_counter() - t_start)
    envs.close()
    return rate


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=float, default=15.0)
    a = p.parse_args()
    rows = []
    for n in [1, 2, 4, 8, 12, 16, 24, 32]:
        r = bench(n, seconds=a.seconds)
        rows.append({"num_envs": n, "size": 84, "agent_steps_per_s": round(r, 1)})
        print(json.dumps(rows[-1]), flush=True)
    for size in [42, 64, 96, 128]:
        r = bench(16, size=size, seconds=a.seconds)
        rows.append({"num_envs": 16, "size": size, "agent_steps_per_s": round(r, 1)})
        print(json.dumps(rows[-1]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))
