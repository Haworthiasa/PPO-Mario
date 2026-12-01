"""Ghi video mp4 của một lượt đã ghi trong tệp của policy_profile.py, bằng cách chơi lại đúng các hành động đã ghi.

    python experiments/more_levels_analysis/replay_video.py <profile.json> <ckpt> --episode 3 --out 5-2.mp4
    python experiments/more_levels_analysis/replay_video.py <profile.json> <ckpt> --pick pit --out 5-2.mp4

Trình giả lập tất định: cùng seed reset, cùng số bước NOOP, cùng chuỗi hành động thì ra đúng lượt đã ghi (không cần chạy
lại mạng). --pick chọn lượt đầu tiên thỏa điều kiện: "pit" = chết ở x 2336–2495 (hố sau đám bọ đen của 5-2), "flag" =
chạm cờ. Chỉ để xem; không dùng cho huấn luyện hay chấm.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import imageio.v3 as iio
import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import NOOP

PICKS = {"pit": lambda e: not e["flag"] and 2336 <= e["x_end"] < 2496, "flag": lambda e: e["flag"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("ckpt", help="checkpoint đã dùng khi ghi profile (chỉ để lấy cấu hình env)")
    ap.add_argument("--episode", type=int, default=None)
    ap.add_argument("--pick", choices=sorted(PICKS), default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.profile))
    if a.episode is not None:
        e = next(e for e in d["episodes"] if e["episode"] == a.episode)
    else:
        e = next(e for e in d["episodes"] if PICKS[a.pick](e))
    seed = int(Path(a.profile).stem.split("seed")[-1])
    cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["config"]
    env = make_env(d["level"], **dict(cfg["env"], eval_mode=True, record_frames=True))
    try:
        env.reset(seed=seed + e["episode"])
        for _ in range(e["noop"]):
            env.step(NOOP)
        info = {}
        for act in e["actions"]:
            _, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        frames = list(env.get_wrapper_attr("frames"))
    finally:
        env.close()
    x, flag = int(info.get("x_pos", 0)), bool(info.get("flag_get", False))
    if (x, flag) != (e["x_end"], e["flag"]):
        print(f"CẢNH BÁO: chơi lại ra x {x}, cờ {flag}; tệp ghi x {e['x_end']}, cờ {e['flag']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(a.out, np.stack(frames), fps=60, codec="libx264")
    print(f"{a.out}: lượt {e['episode']} (NOOP {e['noop']}), x cuối {x}, chạm cờ {flag}, {len(frames)} khung hình")


if __name__ == "__main__":
    main()
