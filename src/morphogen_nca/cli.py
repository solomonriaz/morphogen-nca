"""Command-line interface for morphogen-nca."""

from __future__ import annotations

import argparse

from morphogen_nca.train import TrainConfig, run_ablation_suite
from morphogen_nca.viz import generate_assets


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="morphogen-nca",
        description="Train self-healing goal-conditioned Neural Cellular Automata and export browser demo.",
    )
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=80)
    parser.add_argument("--n-channels", type=int, default=12)
    parser.add_argument(
        "--n-damage", type=int, default=2, help="Lowest-loss pool samples wounded per batch."
    )
    parser.add_argument("--lr", type=float, default=3.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="artifacts")
    parser.add_argument("--demo-out", type=str, default="demo/index.html")
    args = parser.parse_args()

    cfg = TrainConfig(
        size=args.size,
        steps=args.steps,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        n_channels=args.n_channels,
        lr=args.lr,
        n_damage=args.n_damage,
        seed=args.seed,
    )
    model, summary = run_ablation_suite(cfg, out_dir=args.out_dir)
    saved, parity_err = generate_assets(model, summary, out_dir=args.out_dir, demo_out=args.demo_out)
    print(f"[morphogen-nca] Parity max |diff|={parity_err:.2e}")
    print("[morphogen-nca] Saved:", [str(p) for p in saved])


if __name__ == "__main__":
    main()
