"""Mạng actor–critic cho ảnh Mario.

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


class ActorCritic(nn.Module):
    """Thân CNN dùng chung, hai đầu ra: logits của chính sách và giá trị trạng thái.

    Thân CNN nhận ảnh xếp chồng 84×84. Đầu chính sách khởi tạo với gain nhỏ
    để phân phối hành động ban đầu gần đều. Đầu critic trả một giá trị cho mỗi ảnh.
    """

    def __init__(self, n_actions: int, in_channels: int = 4):
        super().__init__()
        self.trunk = nn.Sequential(
            _init(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), gain=np.sqrt(2)),
            nn.ReLU(),
            _init(nn.Conv2d(32, 64, kernel_size=4, stride=2), gain=np.sqrt(2)),
            nn.ReLU(),
            _init(nn.Conv2d(64, 64, kernel_size=3, stride=1), gain=np.sqrt(2)),
            nn.ReLU(),
            nn.Flatten(),
            _init(nn.Linear(3136, 512), gain=np.sqrt(2)),
            nn.ReLU(),
        )
        self.policy = _init(nn.Linear(512, n_actions), gain=0.01)
        self.value = _init(nn.Linear(512, 1), gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = obs.float() / 255.0
        features = self.trunk(x)
        logits = self.policy(features)
        value = self.value(features).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lấy mẫu từ chính sách hiện tại và trả action, log-prob, value trên CPU."""
        device = next(self.parameters()).device
        logits, value = self(obs.to(device))
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.cpu(), dist.log_prob(action).cpu(), value.cpu()
