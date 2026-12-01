"""Chi phí tính toán của IMPALA-CNN so với Nature-CNN của nhóm (không huấn luyện, chỉ đo thời gian).

Đo trên thiết bị chọn (cpu / cuda):
  - một bước gradient trên mini-batch 256 (forward + backward + Adam), như ppo_update;
  - một lần chọn hành động cho N môi trường (forward không gradient, gồm chép ảnh uint8 lên thiết bị và chép kết quả
    về CPU), như model.act() trong vòng thu dữ liệu;
  - bộ nhớ GPU cao nhất khi huấn luyện mini-batch 256.
Các biến thể: Nature-CNN của mario_ppo/model.py; IMPALA-CNN 16-32-32 (Espeholt và cộng sự 2018) trên ảnh 84x84;
IMPALA-CNN 16-32-32 với ảnh thu nhỏ về 64x64 bên trong mạng (như Procgen); IMPALA-CNN rộng gấp đôi 32-64-64.

    python experiments/impala_cost.py --device cuda --envs 16
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mario_ppo.model import ActorCritic  # noqa: E402


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class Impala(nn.Module):
    """IMPALA-CNN: mỗi tầng conv 3x3 -> max-pool 3x3 bước 2 -> 2 khối dư; cuối cùng ReLU, FC 256."""

    def __init__(self, n_actions=7, chans=(16, 32, 32), size=84):
        super().__init__()
        self.size = size
        layers, c_in = [], 4
        for c in chans:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.MaxPool2d(3, 2, padding=1), Res(c), Res(c)]
            c_in = c
        self.body = nn.Sequential(*layers, nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.body(torch.zeros(1, 4, size, size)).shape[1]
        self.fc = nn.Linear(n, 256)
        self.pi, self.v = nn.Linear(256, n_actions), nn.Linear(256, 1)

    def forward(self, obs):
        x = obs.float() / 255.0
        if self.size != x.shape[-1]:
            x = F.interpolate(x, size=(self.size, self.size), mode="area")
        h = F.relu(self.fc(self.body(x)))
        return self.pi(h), self.v(h).squeeze(-1)


def macs(model):
    total = 0

    def hook(m, i, o):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += o.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1]
        else:
            total += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(torch.zeros(1, 4, 84, 84, dtype=torch.uint8, device=next(model.parameters()).device))
    for h in hs:
        h.remove()
    return total


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def train_step_time(model, dev, batch=256, reps=30):
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-5)
    x = torch.randint(0, 255, (batch, 4, 84, 84), dtype=torch.uint8, device=dev)
    a = torch.randint(0, 7, (batch,), device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(reps + 5):
        if i == 5:
            sync(dev)
            t = time.perf_counter()
        logits, v = model(x)
        dist = torch.distributions.Categorical(logits=logits)
        loss = -dist.log_prob(a).mean() + v.pow(2).mean() - 0.01 * dist.entropy().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
    sync(dev)
    dt = (time.perf_counter() - t) / reps
    mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")
    return dt, mem


@torch.no_grad()
def act_time(model, dev, envs, reps=200):
    x = torch.randint(0, 255, (envs, 4, 84, 84), dtype=torch.uint8)  # ảnh đến từ trình giả lập, nằm trên CPU
    for i in range(reps + 20):
        if i == 20:
            sync(dev)
            t = time.perf_counter()
        logits, v = model(x.to(dev))
        action = torch.distributions.Categorical(logits=logits).sample()
        action.cpu(), v.cpu()
    sync(dev)
    return (time.perf_counter() - t) / reps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda")
    p.add_argument("--envs", type=int, default=16)
    p.add_argument("--threads", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print("GPU:", torch.cuda.get_device_name(0))
    variants = [("Nature-CNN (model.py)", lambda: ActorCritic(7)),
                ("IMPALA 16-32-32, 84x84", lambda: Impala()),
                ("IMPALA 16-32-32, thu về 64x64", lambda: Impala(size=64)),
                ("IMPALA 32-64-64, 84x84", lambda: Impala(chans=(32, 64, 64)))]
    print(f"{'mạng':32s} {'tham số':>9} {'MAC/ảnh':>9} {'bước grad 256':>14} {'act ' + str(args.envs) + ' env':>11} {'VRAM':>8}")
    for name, make in variants:
        m = make().to(dev)
        n_params = sum(q.numel() for q in m.parameters())
        mc = macs(m)
        t_train, mem = train_step_time(m, dev)
        t_act = act_time(m, dev, args.envs)
        print(f"{name:32s} {n_params / 1e6:8.2f}M {mc / 1e6:8.1f}M {t_train * 1000:11.1f} ms {t_act * 1000:8.2f} ms "
              f"{mem:6.0f} MB")


if __name__ == "__main__":
    main()
