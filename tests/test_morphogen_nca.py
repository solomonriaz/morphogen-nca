"""Unit and parity tests for morphogen-nca."""

from __future__ import annotations

import json

import torch

from morphogen_nca.model import MorphogenNCA, NCAConfig, make_seed
from morphogen_nca.targets import build_targets
from morphogen_nca.train import bisect_damage, rgba_iou_and_psnr
from morphogen_nca.viz import export_weights_dict, verify_js_parity


def test_targets_shape_and_bounds() -> None:
    tg = build_targets(size=32)
    assert tg.shape == (3, 4, 32, 32)
    assert tg.min().item() >= 0.0
    assert tg.max().item() <= 1.0
    # Each morphology must have substantial foreground coverage.
    for i in range(3):
        frac = (tg[i, 3] > 0.2).float().mean().item()
        assert 0.12 < frac < 0.75


def test_zero_init_stability_and_zero_shot_scaling() -> None:
    model = MorphogenNCA(NCAConfig(n_channels=12, n_goals=3, hidden_dim=32))
    goal = torch.tensor([[1.0, 0.0, 0.0]])
    for size in (16, 32, 48):
        seed = make_seed(1, size, n_channels=12)
        out = model(seed, goal, steps=4, deterministic=True)
        assert out.shape == (1, 12, size, size)
        assert torch.allclose(out, seed, atol=1e-6)


def test_bisect_damage_zeroes_half_canvas() -> None:
    x = torch.ones(2, 12, 32, 32)
    damaged = bisect_damage(x, fraction=0.5, axis="vertical")
    assert damaged[..., :, :16].sum().item() == 2 * 12 * 32 * 16
    assert damaged[..., :, 16:].sum().item() == 0.0


def test_iou_identity() -> None:
    tg = build_targets(size=16)
    iou, psnr = rgba_iou_and_psnr(tg, tg)
    assert abs(iou - 1.0) < 1e-6
    assert psnr > 70.0


def test_pytorch_to_js_parity() -> None:
    # Randomize weights slightly so parity tests non-trivial FiLM + Sobel + ReLU math.
    model = MorphogenNCA(NCAConfig(n_channels=12, n_goals=3, hidden_dim=24, seed=7))
    with torch.no_grad():
        torch.nn.init.normal_(model.conv2.weight, std=0.05)
        torch.nn.init.normal_(model.film_gamma.weight, std=0.1)
        torch.nn.init.normal_(model.film_beta.weight, std=0.1)
    weights = export_weights_dict(model)
    max_err = verify_js_parity(model, weights)
    assert max_err < 1e-4


def test_shipped_checkpoint_is_a_persistent_attractor() -> None:
    # The browser demo runs the shipped genome indefinitely with stochastic updates, so the
    # grown organism must stay close to its target long after the training rollout horizon.
    from pathlib import Path

    ckpt_path = Path(__file__).resolve().parents[1] / "artifacts" / "morphogen_nca.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = MorphogenNCA(NCAConfig(**ckpt["nca_cfg"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    report = json.loads((ckpt_path.parent / "report.json").read_text())
    size = int(report["cfg"]["size"])
    targets = build_targets(size=size)
    torch.manual_seed(0)
    with torch.no_grad():
        x = model(make_seed(3, size, model.cfg.n_channels), torch.eye(3), steps=1000)
    iou, _ = rgba_iou_and_psnr(x[:, :4], targets)
    assert iou > 0.75
    assert x.abs().max().item() < 10.0
