"""Training with persistent sample pool + curriculum damage, plus quantitative ablations."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from morphogen_nca.model import MorphogenNCA, NCAConfig, make_seed
from morphogen_nca.targets import TARGET_NAMES, build_targets


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for MorphogenNCA training and regeneration ablation study."""

    size: int = 32
    steps: int = 900
    batch_size: int = 12
    pool_size: int = 96
    lr: float = 2.5e-3
    hidden_dim: int = 96
    n_channels: int = 12
    use_pool: bool = True
    use_damage: bool = True
    n_damage: int = 2
    seed: int = 42
    device: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def rgba_iou_and_psnr(pred_rgba: torch.Tensor, target_rgba: torch.Tensor) -> tuple[float, float]:
    """Compute foreground alpha IoU and RGBA PSNR for [B, 4, H, W] or [4, H, W] tensors."""
    p = torch.clamp(pred_rgba, 0.0, 1.0)
    t = torch.clamp(target_rgba, 0.0, 1.0)
    pa = p[..., 3, :, :] > 0.2
    ta = t[..., 3, :, :] > 0.2
    inter = (pa & ta).float().sum().item()
    union = (pa | ta).float().sum().item()
    iou = inter / max(union, 1e-6)
    mse = F.mse_loss(p, t).item()
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-8))
    return float(iou), float(psnr)


def _apply_random_damage(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Punch circular wounds or clean half-plane amputations into a batch subset."""
    out = x.clone()
    bsz, _, h, w = out.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=out.device),
        torch.linspace(-1.0, 1.0, w, device=out.device),
        indexing="ij",
    )
    for i in range(bsz):
        mode = int(torch.randint(0, 2, (1,), generator=generator).item())
        if mode == 0:
            cx = float((torch.rand(1, generator=generator).item() - 0.5) * 0.9)
            cy = float((torch.rand(1, generator=generator).item() - 0.5) * 0.9)
            r = 0.28 + 0.20 * float(torch.rand(1, generator=generator).item())
            mask = (((xx - cx) ** 2 + (yy - cy) ** 2) > (r**2)).float()
        else:
            axis = int(torch.randint(0, 2, (1,), generator=generator).item())
            side = int(torch.randint(0, 2, (1,), generator=generator).item())
            cut = float((torch.rand(1, generator=generator).item() - 0.5) * 0.35)
            coord = xx if axis == 0 else yy
            mask = (coord > cut).float() if side == 0 else (coord < cut).float()
        out[i] = out[i] * mask.unsqueeze(0)
    return out


def bisect_damage(x: torch.Tensor, fraction: float = 0.5, axis: str = "vertical") -> torch.Tensor:
    """Deterministically amputate a fraction of the organism along a clean surgical cut."""
    out = x.clone()
    w = out.shape[-1]
    cut = max(1, int(round(w * (1.0 - fraction))))
    if axis == "vertical":
        out[..., :, cut:] = 0.0
    else:
        out[..., cut:, :] = 0.0
    return out


def train_variant(
    cfg: TrainConfig,
    targets: torch.Tensor,
    tag: str,
) -> tuple[MorphogenNCA, dict[str, Any]]:
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    n_goals = targets.shape[0]
    targets = targets.to(device)

    nca_cfg = NCAConfig(
        n_channels=cfg.n_channels,
        n_goals=n_goals,
        hidden_dim=cfg.hidden_dim,
        fire_rate=0.5,
        seed=cfg.seed,
    )
    model = MorphogenNCA(nca_cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=cfg.lr * 0.08)

    # Persistent replay pool stores (state, goal_idx) pairs.
    pool_states = make_seed(cfg.pool_size, cfg.size, cfg.n_channels, device=device)
    pool_goals = torch.arange(cfg.pool_size, device=device) % n_goals

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for step in range(1, cfg.steps + 1):
        model.train()
        opt.zero_grad()

        if cfg.use_pool:
            sel = torch.randperm(cfg.pool_size, generator=g)[: cfg.batch_size].to(device)
            x = pool_states[sel].clone()
            g_idx = pool_goals[sel].clone()
            # Rank slots by loss: the highest-loss slot is replaced by a fresh seed, and only
            # the lowest-loss (most mature) slots are wounded. Damaging few, mature samples
            # lets the rest of the pool age for hundreds of steps, which is what teaches the
            # target to be a persistent attractor rather than a transient.
            with torch.no_grad():
                slot_losses = ((x[:, :4] - targets[g_idx]) ** 2).mean(dim=(1, 2, 3))
                order = torch.argsort(slot_losses, descending=True).tolist()
                worst = order[0]
                x[worst] = make_seed(1, cfg.size, cfg.n_channels, device=device)[0]
                g_idx[worst] = int(torch.randint(0, n_goals, (1,), generator=g).item())
                if cfg.use_damage and step > 100:
                    n_dmg = max(0, min(cfg.n_damage, cfg.batch_size - 1))
                    dmg_slots = order[len(order) - n_dmg :] if n_dmg else []
                    if dmg_slots:
                        x[dmg_slots] = _apply_random_damage(x[dmg_slots], g)
        else:
            x = make_seed(cfg.batch_size, cfg.size, cfg.n_channels, device=device)
            g_idx = torch.arange(cfg.batch_size, device=device) % n_goals

        goal_oh = F.one_hot(g_idx, num_classes=n_goals).float()
        if not cfg.use_pool and cfg.use_damage and step > 100:
            # Damage-only ablation: grow halfway, amputate, then continue growing.
            half = int(torch.randint(20, 28, (1,), generator=g).item())
            x = model(x, goal_oh, steps=half)
            x_dmg = _apply_random_damage(x[: max(1, cfg.batch_size // 2)], g)
            x = torch.cat([x_dmg, x[max(1, cfg.batch_size // 2) :]], dim=0)
            n_iter = int(torch.randint(20, 28, (1,), generator=g).item())
        else:
            n_iter = int(torch.randint(30, 44, (1,), generator=g).item())

        x = model(x, goal_oh, steps=n_iter)
        rgba_pred = x[:, :4]
        target_batch = targets[g_idx]
        loss_mse = ((rgba_pred - target_batch) ** 2).mean()
        # Overflow penalty keeps hidden channels and RGB within clean dynamic range.
        loss_overflow = (x - torch.clamp(x, -1.5, 1.5)).pow(2).mean()
        loss = loss_mse + 0.1 * loss_overflow
        loss.backward()

        # Normalize per-parameter gradients for rock-solid NCA optimization.
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(p.grad.norm() + 1e-8)
        opt.step()
        sched.step()

        if cfg.use_pool:
            with torch.no_grad():
                pool_states[sel] = x.detach()
                pool_goals[sel] = g_idx.detach()

        if step == 1 or step % 75 == 0 or step == cfg.steps:
            model.eval()
            with torch.no_grad():
                seed_eval = make_seed(n_goals, cfg.size, cfg.n_channels, device=device)
                g_eye = torch.eye(n_goals, device=device)
                grown = model(seed_eval, g_eye, steps=64, deterministic=True)
                iou, psnr = rgba_iou_and_psnr(grown[:, :4], targets)
            history.append(
                {
                    "step": float(step),
                    "loss": float(loss_mse.item()),
                    "growth_iou": iou,
                    "growth_psnr": psnr,
                }
            )
            print(
                f"  [{tag}] step {step:4d}/{cfg.steps} | mse={loss_mse.item():.4f} | "
                f"iou={iou*100:.1f}% | psnr={psnr:.1f}dB | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return model, {"tag": tag, "train_seconds": float(elapsed), "history": history}


@torch.no_grad()
def evaluate_model(
    model: MorphogenNCA,
    targets: torch.Tensor,
    size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate growth, 25/50/70% surgical regeneration, long-term stability, and live morphing."""
    model.eval()
    n_goals = targets.shape[0]
    g_eye = torch.eye(n_goals, device=device)
    targets = targets.to(device)

    # 1. Growth accuracy over time t=0..96 (48 expected stochastic updates at fire_rate=0.5).
    x = make_seed(n_goals, size, model.cfg.n_channels, device=device)
    per_goal_iou: dict[str, float] = {}
    per_goal_psnr: dict[str, float] = {}
    growth_frames: list[np.ndarray] = []
    for t in range(1, 97):
        x = model.step(x, g_eye, deterministic=True)
        if t % 4 == 0:
            growth_frames.append(torch.clamp(x[:, :4], 0.0, 1.0).cpu().numpy())
    mature = x.clone()
    for i, name in enumerate(TARGET_NAMES[:n_goals]):
        iou, psnr = rgba_iou_and_psnr(mature[i : i + 1, :4], targets[i : i + 1])
        per_goal_iou[name] = iou
        per_goal_psnr[name] = psnr
    mean_iou, mean_psnr = rgba_iou_and_psnr(mature[:, :4], targets)

    # 2. Regeneration recovery curves after 25%, 50%, 70% vertical amputation.
    regen_curves: dict[str, list[dict[str, float]]] = {}
    regen_frames: list[np.ndarray] = []
    for frac in (0.25, 0.50, 0.70):
        xd = bisect_damage(mature, fraction=frac, axis="vertical")
        curve: list[dict[str, float]] = []
        for t in range(0, 109):
            if t % 4 == 0:
                ri, rp = rgba_iou_and_psnr(xd[:, :4], targets)
                curve.append({"step": float(t), "iou": ri, "psnr": rp})
            if frac == 0.50 and t % 4 == 0:
                regen_frames.append(torch.clamp(xd[:, :4], 0.0, 1.0).cpu().numpy())
            xd = model.step(xd, g_eye, deterministic=True)
        regen_curves[f"cut_{int(frac * 100)}pct"] = curve

    # 3. Long-term attractor stability t=72 -> 288 (216 extra steps).
    xs = mature.clone()
    stability_curve: list[dict[str, float]] = []
    for t in range(0, 217):
        if t % 12 == 0:
            si, _ = rgba_iou_and_psnr(xs[:, :4], targets)
            stability_curve.append({"step": float(72 + t), "iou": si})
        xs = model.step(xs, g_eye, deterministic=True)

    # 4. Morphogenetic species switching: Lotus -> Butterfly -> Crystal!
    morph_state = mature[0:1].clone()
    morph_frames: list[np.ndarray] = []
    morph_iou_curve: list[dict[str, float]] = []
    for t in range(0, 128):
        goal_idx = 1 if t < 64 else 2
        g_vec = F.one_hot(torch.tensor([goal_idx], device=device), num_classes=n_goals).float()
        if t % 4 == 0:
            morph_frames.append(torch.clamp(morph_state[0, :4], 0.0, 1.0).cpu().numpy())
            i_lot, _ = rgba_iou_and_psnr(morph_state[:, :4], targets[0:1])
            i_but, _ = rgba_iou_and_psnr(morph_state[:, :4], targets[1:2])
            i_cry, _ = rgba_iou_and_psnr(morph_state[:, :4], targets[2:3])
            morph_iou_curve.append(
                {"step": float(t), "lotus": i_lot, "butterfly": i_but, "crystal": i_cry}
            )
        morph_state = model.step(morph_state, g_vec, deterministic=True)

    return {
        "growth_iou": mean_iou,
        "growth_psnr": mean_psnr,
        "per_goal_iou": per_goal_iou,
        "per_goal_psnr": per_goal_psnr,
        "regen_curves": regen_curves,
        "stability_curve": stability_curve,
        "morph_curve": morph_iou_curve,
        "growth_frames": np.stack(growth_frames, axis=0),
        "regen_frames": np.stack(regen_frames, axis=0),
        "morph_frames": np.stack(morph_frames, axis=0),
    }


def run_ablation_suite(
    base_cfg: TrainConfig | None = None, out_dir: Path | str = "artifacts"
) -> tuple[MorphogenNCA, dict[str, Any]]:
    cfg = base_cfg if base_cfg is not None else TrainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    targets = build_targets(size=cfg.size, device=device)

    specs = [
        ("pool_and_damage", True, True, "MorphogenNCA (Pool + Damage)"),
        ("damage_only", False, True, "Damage-Only (No Pool)"),
        ("naive_growth", False, False, "Naive Growth (No Pool/Damage)"),
    ]

    hero_model: MorphogenNCA | None = None
    hero_eval: dict[str, Any] = {}
    summary: dict[str, Any] = {"cfg": cfg.to_dict(), "variants": {}}

    for tag, use_pool, use_damage, label in specs:
        v_steps = cfg.steps if tag == "pool_and_damage" else min(cfg.steps, 450)
        v_cfg = TrainConfig(
            **{**cfg.to_dict(), "steps": v_steps, "use_pool": use_pool, "use_damage": use_damage}
        )
        print(f"[morphogen-nca] Training {label} ({v_cfg.steps} steps)...")
        mod, info = train_variant(v_cfg, targets, tag=tag)
        ev = evaluate_model(mod, targets, cfg.size, device)
        print(
            f"  -> Growth IoU={ev['growth_iou']*100:.1f}% | "
            f"50% Cut Final IoU={ev['regen_curves']['cut_50pct'][-1]['iou']*100:.1f}% | "
            f"Long-term t=288 IoU={ev['stability_curve'][-1]['iou']*100:.1f}% | "
            f"Time={info['train_seconds']:.1f}s"
        )
        summary["variants"][tag] = {
            "label": label,
            "param_count": mod.count_parameters(),
            "train_seconds": info["train_seconds"],
            "train_history": info["history"],
            "growth_iou": ev["growth_iou"],
            "growth_psnr": ev["growth_psnr"],
            "per_goal_iou": ev["per_goal_iou"],
            "per_goal_psnr": ev["per_goal_psnr"],
            "regen_curves": ev["regen_curves"],
            "stability_curve": ev["stability_curve"],
            "morph_curve": ev["morph_curve"],
        }
        if tag == "pool_and_damage":
            hero_model = mod
            hero_eval = ev
            torch.save(
                {"nca_cfg": mod.cfg.to_dict(), "state_dict": mod.state_dict()},
                out / "morphogen_nca.pt",
            )

    assert hero_model is not None
    np.savez_compressed(
        out / "hero_rollout.npz",
        targets=targets.cpu().numpy(),
        growth_frames=hero_eval["growth_frames"],
        regen_frames=hero_eval["regen_frames"],
        morph_frames=hero_eval["morph_frames"],
    )
    (out / "report.json").write_text(json.dumps(summary, indent=2))
    return hero_model, summary
