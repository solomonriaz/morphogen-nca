"""Procedural crisp RGBA target morphologies for goal-conditioned morphogenesis."""

from __future__ import annotations

import math

import numpy as np
import torch

TARGET_NAMES = ("lotus", "butterfly", "crystal")


def _alpha_over(canvas: np.ndarray, rgb: tuple[float, float, float], mask: np.ndarray) -> None:
    """Composite premultiplied-alpha RGB layer onto [H, W, 4] canvas."""
    a = np.clip(mask, 0.0, 1.0)[..., None]
    col = np.asarray(rgb, dtype=np.float32).reshape(1, 1, 3)
    src_rgb = col * a
    dst_rgb = canvas[..., :3]
    dst_a = canvas[..., 3:4]
    out_a = a + dst_a * (1.0 - a)
    out_rgb = src_rgb + dst_rgb * (1.0 - a)
    canvas[..., :3] = out_rgb
    canvas[..., 3:4] = out_a


def _grid(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx**2 + yy**2)
    th = np.arctan2(yy, xx)
    return xx, yy, rr, th


def _make_lotus(size: int) -> np.ndarray:
    canvas = np.zeros((size, size, 4), dtype=np.float32)
    _, _, rr, th = _grid(size)
    # Outer teal-cyan 6-petal corolla.
    r_outer = 0.50 + 0.24 * np.cos(6.0 * th)
    _alpha_over(canvas, (0.14, 0.80, 0.84), (r_outer - rr) * 14.0)
    # Inner magenta-coral rotated petals.
    r_mid = 0.34 + 0.16 * np.cos(6.0 * th + math.pi / 6.0)
    _alpha_over(canvas, (0.96, 0.38, 0.68), (r_mid - rr) * 16.0)
    # Golden stamen core.
    _alpha_over(canvas, (1.00, 0.80, 0.16), (0.20 - rr) * 20.0)
    return np.clip(canvas, 0.0, 1.0)


def _make_butterfly(size: int) -> np.ndarray:
    canvas = np.zeros((size, size, 4), dtype=np.float32)
    xx, yy, _, _ = _grid(size)
    ax = np.abs(xx)
    # Upper wings (amber-orange).
    w_up = 1.0 - (((ax - 0.36) / 0.33) ** 2 + ((yy + 0.18) / 0.30) ** 2)
    # Lower wings (coral-gold).
    w_lo = 1.0 - (((ax - 0.26) / 0.22) ** 2 + ((yy - 0.26) / 0.24) ** 2)
    _alpha_over(canvas, (1.00, 0.56, 0.10), w_up * 7.0)
    _alpha_over(canvas, (0.95, 0.32, 0.28), w_lo * 8.0)
    # Wing cyan eye-spots.
    spot_up = 1.0 - (((ax - 0.42) / 0.10) ** 2 + ((yy + 0.20) / 0.10) ** 2)
    _alpha_over(canvas, (0.25, 0.90, 0.98), spot_up * 10.0)
    # Dark obsidian thorax + head.
    body = 1.0 - ((ax / 0.09) ** 2 + ((yy - 0.02) / 0.46) ** 2)
    _alpha_over(canvas, (0.14, 0.18, 0.26), body * 10.0)
    return np.clip(canvas, 0.0, 1.0)


def _make_crystal(size: int) -> np.ndarray:
    canvas = np.zeros((size, size, 4), dtype=np.float32)
    xx, yy, rr, th = _grid(size)
    # Outer violet diamond/hexagonal star.
    star = np.maximum(np.abs(xx) * 0.95 + np.abs(yy) * 0.95, np.abs(yy) * 1.15)
    mask_outer = (0.76 - star) * 14.0
    _alpha_over(canvas, (0.56, 0.34, 0.96), mask_outer)
    # Inner rotated emerald prism facets.
    rx = 0.7071 * (xx - yy)
    ry = 0.7071 * (xx + yy)
    diamond = np.abs(rx) + np.abs(ry)
    _alpha_over(canvas, (0.18, 0.92, 0.62), (0.56 - diamond) * 16.0)
    # Bright white-cyan crystalline nucleus.
    _alpha_over(canvas, (0.88, 0.98, 1.00), (0.18 - rr + 0.03 * np.cos(4.0 * th)) * 22.0)
    return np.clip(canvas, 0.0, 1.0)


def build_targets(size: int = 32, device: torch.device | str = "cpu") -> torch.Tensor:
    """Return [3, 4, size, size] premultiplied RGBA target morphologies."""
    arr = np.stack([_make_lotus(size), _make_butterfly(size), _make_crystal(size)], axis=0)
    # Convert HWC -> CHW.
    return torch.from_numpy(arr.transpose(0, 3, 1, 2)).float().to(device)
