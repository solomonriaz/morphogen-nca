"""Goal-conditioned FiLM Neural Cellular Automata with steerable Sobel perception."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NCAConfig:
    """Architecture hyperparameters for MorphogenNCA."""

    n_channels: int = 12
    n_goals: int = 3
    hidden_dim: int = 96
    fire_rate: float = 0.5
    alive_threshold: float = 0.1
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_seed(
    batch_size: int,
    size: int,
    n_channels: int = 12,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Create center single-pixel seed with alpha=1 and hidden channels=1."""
    x = torch.zeros(batch_size, n_channels, size, size, device=device, dtype=torch.float32)
    c = size // 2
    x[:, 3:, c, c] = 1.0
    return x


class MorphogenNCA(nn.Module):
    """Differentiable local cellular automaton with FiLM goal conditioning & steerable gradients.

    Each cell observes its own state and local Sobel (dx, dy) gradients rotated by angle theta.
    A FiLM layer modulates the hidden representation conditioned on goal vector g (one-hot or
    smoothly interpolated), letting a single compact genome grow and morph between organisms.
    """

    def __init__(self, cfg: NCAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else NCAConfig()
        torch.manual_seed(self.cfg.seed)

        c = self.cfg.n_channels
        h = self.cfg.hidden_dim

        # Normalized 3x3 Sobel filters for spatial perception.
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = sobel_x.T
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

        self.conv1 = nn.Conv2d(c * 3, h, kernel_size=1)
        self.film_gamma = nn.Linear(self.cfg.n_goals, h, bias=False)
        self.film_beta = nn.Linear(self.cfg.n_goals, h, bias=False)
        self.conv2 = nn.Conv2d(h, c, kernel_size=1, bias=False)

        # Initialize residual update to zero so early training stays perfectly stable.
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_beta.weight)

    def perceive(self, x: torch.Tensor, angle: float = 0.0) -> torch.Tensor:
        """Apply identity and optionally rotated Sobel gradient kernels per channel."""
        c = x.shape[1]
        kx = self.sobel_x.expand(c, 1, 3, 3)
        ky = self.sobel_y.expand(c, 1, 3, 3)
        x_pad = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0)
        gx = F.conv2d(x_pad, kx, groups=c)
        gy = F.conv2d(x_pad, ky, groups=c)
        if angle != 0.0:
            ca = math.cos(angle)
            sa = math.sin(angle)
            rx = ca * gx + sa * gy
            ry = -sa * gx + ca * gy
            gx, gy = rx, ry
        return torch.cat([x, gx, gy], dim=1)

    @staticmethod
    def alive_mask(x: torch.Tensor, threshold: float = 0.1) -> torch.Tensor:
        return F.max_pool2d(x[:, 3:4], kernel_size=3, stride=1, padding=1) > threshold

    def delta(self, x: torch.Tensor, goal: torch.Tensor, angle: float = 0.0) -> torch.Tensor:
        """Deterministic cell state update delta (without stochastic update mask)."""
        p = self.perceive(x, angle=angle)
        h = self.conv1(p)
        gamma = self.film_gamma(goal).unsqueeze(-1).unsqueeze(-1)
        beta = self.film_beta(goal).unsqueeze(-1).unsqueeze(-1)
        h = F.relu(h * (1.0 + gamma) + beta)
        return self.conv2(h)

    def step(
        self,
        x: torch.Tensor,
        goal: torch.Tensor,
        fire_rate: float | None = None,
        angle: float = 0.0,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Execute one synchronous or stochastic cellular update step."""
        pre_alive = self.alive_mask(x, self.cfg.alive_threshold)
        dx = self.delta(x, goal, angle=angle)
        if deterministic:
            x = x + dx * self.cfg.fire_rate
        else:
            p = self.cfg.fire_rate if fire_rate is None else fire_rate
            mask = (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) <= p).float()
            x = x + dx * mask
        post_alive = self.alive_mask(x, self.cfg.alive_threshold)
        life = (pre_alive & post_alive).float()
        x = x * life
        # Keep visible RGBA channels bounded softly during inference (keep gradients live in training).
        return x

    def forward(
        self,
        x: torch.Tensor,
        goal: torch.Tensor,
        steps: int,
        fire_rate: float | None = None,
        angle: float = 0.0,
        deterministic: bool = False,
    ) -> torch.Tensor:
        for _ in range(steps):
            x = self.step(x, goal, fire_rate=fire_rate, angle=angle, deterministic=deterministic)
        return x

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
