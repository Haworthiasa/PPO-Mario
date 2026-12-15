"""Chụp khung hình gốc của game (256x240) khi mạng nộp chơi qua các chỗ khó, để minh họa màn trong báo cáo.

    python docs/report-v2/capture_frames.py

Chạy mạng trong `submission/` bằng chuỗi wrapper khi chấm (`eval_mode=True`), lấy mẫu hành động như `evaluate.py`.
Với mỗi màn, chọn lượt đầu tiên chạm cờ, rồi lấy khung hình ở bước Mario vừa tới mốc x, ngay trước chỗ khó nhất. Ghi figures/frames.pdf/png.
Chỉ để vẽ: không ảnh nào ở đây được dùng để huấn luyện.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from mario_ppo.env import make_env
from mario_ppo.evaluate import load_model

OUT = Path(__file__).resolve().parent / "figures"

# (màn, mốc x, chú thích). Mốc x đặt ngay trước vùng chết đo được ở Hình xhist, để mối nguy nằm bên phải Mario.
# 4-1: x 2030 cho thấy ống có cây ăn thịt ở bên phải Mario, Lakitu ở góc trên trái (vùng chết 1984-2272).
# 2-3: x 2440 cho thấy Mario trên bệ thấp, hố, rồi bệ cao hơn bên phải (vùng chết 2304-2592).
SHOTS = {
    "1-1": [(2400, "1-1: hố giữa hai cầu thang")],
    "4-1": [(2030, "4-1: ống cây ăn thịt")],
    "2-3": [(2440, "2-3: hố lên bệ cao")],
}
LEVEL_COLOR = {"1-1": "#2a78d6", "4-1": "#eb6834", "2-3": "#1baf7a"}  # cùng bảng màu với make_figures.py
HUD_ROWS = 34  # bỏ 34 dòng trên cùng: dòng chữ MARIO / WORLD / TIME


def play(level, marks, seed0=2026, tries=40):
    model, ck = load_model(ROOT / "submission" / f"{level}.pt")
    model.eval()
    env = make_env(level, **dict(ck["config"]["env"], eval_mode=True))
    base = env.unwrapped
    try:
        for t in range(tries):
            torch.manual_seed(seed0 + t)
            obs, info = env.reset(seed=seed0 + t)
            shots, todo, done = {}, sorted(marks), False
            while not done:
                with torch.no_grad():
                    a, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
                obs, _, term, trunc, info = env.step(int(a))
                done = term or trunc
                x = int(info.get("x_pos", 0))
                while todo and x >= todo[0]:
                    shots[todo.pop(0)] = np.array(base.screen, copy=True)
            if info.get("flag_get") and len(shots) == len(marks):
                print(level, "lượt", t, "chạm cờ")
                return shots
    finally:
        env.close()
    raise RuntimeError(f"{level}: không có lượt chạm cờ trong {tries} lần thử")


def main():
    names = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": "TeX Gyre Heros" if "TeX Gyre Heros" in names else "DejaVu Sans",
                         "font.size": 7, "pdf.fonttype": 42})
    levels = list(SHOTS)
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.3), gridspec_kw={"wspace": 0.03, "left": 0.005, "right": 0.995, "top": 0.99, "bottom": 0.1}, squeeze=False)
    for c, level in enumerate(levels):
        shots = play(level, [m for m, _ in SHOTS[level]])
        for r, (mark, label) in enumerate(SHOTS[level]):
            ax = axes[r, c]
            img = shots[mark][HUD_ROWS:]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
                sp.set_color("#888888")
            ax.set_xlabel(label, fontsize=6.5, labelpad=1.5, color=LEVEL_COLOR[level], fontweight="bold")
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "frames.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
    fig.savefig(OUT / "frames.png", dpi=200, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
