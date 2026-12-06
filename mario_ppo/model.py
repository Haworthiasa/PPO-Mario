"""Mạng actor-critic cho ảnh Mario (TODO).

Giao diện mà train.py và evaluate.py dùng (giữ nguyên tên và chữ ký):
  ActorCritic(n_actions, in_channels=4)
  forward(obs)  : obs uint8 (B, C, 84, 84) -> (logits (B, n_actions) float32, value (B,) float32)
  act(obs)      : lấy mẫu hành động, trả (action long (B,), logp (B,), value (B,)) trên CPU, không gradient
Nhóm được tự chọn kiến trúc (số lớp, kênh, IMPALA-CNN, ...) miễn giữ giao diện trên.
"""
import numpy as np
import torch
from torch import nn


def _init(layer, gain=np.sqrt(2)):
    """Khởi tạo trực giao, bias bằng 0 (thường dùng cho PPO)."""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class _ResidualBlock(nn.Module):
    """Khối dư của IMPALA-CNN: x + conv(relu(conv(relu(x))))."""

    def __init__(self, channels):
        super().__init__()
        self.conv0 = _init(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        self.conv1 = _init(nn.Conv2d(channels, channels, kernel_size=3, padding=1))

    def forward(self, x):
        return x + self.conv1(torch.relu(self.conv0(torch.relu(x))))


def _impala_body(in_channels, channels=(16, 32, 32), hidden=256):
    """Thân IMPALA-CNN (Espeholt và cộng sự 2018): mỗi tầng conv 3x3, max-pool 3x3 bước 2, hai khối dư.
    84x84 -> 42 -> 21 -> 11, rồi một lớp ẩn `hidden` nút."""
    layers, c_in, size = [], in_channels, 84
    for c in channels:
        layers += [_init(nn.Conv2d(c_in, c, kernel_size=3, padding=1)),
                   nn.MaxPool2d(kernel_size=3, stride=2, padding=1), _ResidualBlock(c), _ResidualBlock(c)]
        c_in, size = c, (size + 1) // 2
    layers += [nn.ReLU(), nn.Flatten(), _init(nn.Linear(c_in * size * size, hidden)), nn.ReLU()]
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Thân CNN dùng chung, hai đầu ra: logits của chính sách và giá trị trạng thái.

    Mục đích: một mạng vừa là actor (chọn hành động) vừa là critic (ước lượng giá trị cho GAE).
    TODO:
      - __init__: thân CNN nhận (in_channels, 84, 84), đầu chính sách n_actions logits, đầu giá trị 1 số.
        Khởi tạo đầu chính sách với trọng số rất nhỏ (ví dụ gain 0,01) để chính sách ban đầu gần đều.
      - forward: chuẩn hóa điểm ảnh uint8 về [0, 1], chạy thân, trả (logits, value) với value shape (B,).
    """

    def __init__(self, n_actions, in_channels=4, arch="nature"):
        """`arch` (khóa tùy chọn `model.arch` của cấu hình): "nature" (mặc định, như mọi checkpoint đã nộp)
        hoặc "impala" (IMPALA-CNN 16-32-32, lớp ẩn 256)."""
        super().__init__()
        if arch == "impala":
            hidden = 256
            self.body = _impala_body(in_channels, hidden=hidden)
        elif arch == "nature":
            hidden = 512
            # Thân kiểu Nature-CNN: 84x84 -> 20x20 -> 9x9 -> 7x7, rồi một lớp ẩn `hidden` nút dùng chung.
            self.body = nn.Sequential(
                _init(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)), nn.ReLU(),
                _init(nn.Conv2d(32, 64, kernel_size=4, stride=2)), nn.ReLU(),
                _init(nn.Conv2d(64, 64, kernel_size=3, stride=1)), nn.ReLU(),
                nn.Flatten(),
                _init(nn.Linear(64 * 7 * 7, hidden)), nn.ReLU(),
            )
        else:
            raise ValueError(f"model.arch phải là 'nature' hoặc 'impala'; nhận {arch!r}")
        self.policy = _init(nn.Linear(hidden, n_actions), gain=0.01)  # logits ban đầu gần 0: chính sách gần đều
        self.value = _init(nn.Linear(hidden, 1), gain=1.0)
        # Bố cục kênh-cuối cho các lớp tích chập: nhanh hơn khoảng 25% trên CPU, kết quả không đổi.
        self.to(memory_format=torch.channels_last)

    def forward(self, obs):
        x = obs.float() / 255.0
        x = x.contiguous(memory_format=torch.channels_last)
        features = self.body(x)
        return self.policy(features), self.value(features).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        """CÓ SẴN. Lấy mẫu từ chính sách hiện tại; nhận obs ở thiết bị bất kỳ, trả tensor CPU."""
        device = next(self.parameters()).device
        logits, value = self(obs.to(device))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.cpu(), dist.log_prob(action).cpu(), value.cpu()
