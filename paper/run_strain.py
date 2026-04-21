#!/usr/bin/env python3
"""
Entry point for the spatial-split strain experiment.

Both the PINN and baseline NN train ONLY on far-field data (r > 10 mm).
Near-tip data (0.5 < r ≤ 10 mm) is held out purely for evaluation.

Usage
-----
    python paper/run_strain.py                # train both + compare
    python paper/run_strain.py --pinn-only    # train PINN only
    python paper/run_strain.py --compare      # compare pre-trained models
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from compare_strain import compare_strain
from config import DEVICE, PINNConfig, get_default_config
from data_loader_strain import (
    generate_boundary_points,
    generate_collocation_points,
    load_fem_strain_data,
)
from models_strain import BaselineStrainNN, EnrichedPINN
from train_strain import train_baseline_strain, train_pinn_strain


def build_pinn(cfg: PINNConfig, x_scaler, tip_xy) -> EnrichedPINN:
    net = cfg.network
    mat = cfg.material
    return EnrichedPINN(
        x_mean=x_scaler.mean_,
        x_std=np.sqrt(x_scaler.var_),
        mu=mat.mu,
        kappa=mat.kappa,
        hidden_dim=net.hidden_dim,
        num_hidden_layers=net.num_hidden_layers,
        tip_coords=tip_xy,
        K_I_init=net.K_I_init,
    ).to(cfg.device)


def build_baseline(cfg: PINNConfig) -> BaselineStrainNN:
    net = cfg.network
    return BaselineStrainNN(
        hidden_dim=net.hidden_dim,
        num_hidden_layers=net.num_hidden_layers,
    ).to(cfg.device)


def main():
    parser = argparse.ArgumentParser(
        description="Spatial-split strain PINN experiment"
    )
    parser.add_argument("--pinn-only", action="store_true")
    parser.add_argument("--compare", action="store_true",
                        help="Compare pre-trained models (skip training)")
    args = parser.parse_args()

    cfg = get_default_config()
    save_dir = os.path.dirname(os.path.abspath(__file__))
    pinn_path = os.path.join(save_dir, "pinn_strain.pth")
    nn_path   = os.path.join(save_dir, "baseline_strain.pth")

    # ── Load data with spatial split (crack tip detected here) ───────────
    data = load_fem_strain_data(cfg)
    x_scaler = data["x_scaler"]
    tip_xy = data["tip_xy"]  # from gradient-based detection

    # PDE residual points span the FULL domain (not just far-field)
    x_colloc = generate_collocation_points(cfg, x_scaler)
    bc = generate_boundary_points(cfg, x_scaler)

    print(f"\n[run_strain] Device     : {cfg.device}")
    print(f"[run_strain] Plane      : {cfg.material.plane}")
    print(f"[run_strain] Crack tip  : ({tip_xy[0]:.4f}, {tip_xy[1]:.4f}) [detected]")
    print(f"[run_strain] Train pts  : {data['X_train'].shape[0]} (far-field, sparse)")
    print(f"[run_strain] Test pts   : {data['X_test'].shape[0]} (near-tip, unseen)")
    print(f"[run_strain] Collocation: {x_colloc.shape[0]} (full domain)")
    print(f"[run_strain] Boundary   : {bc['x_bc'].shape[0]}")
    print()

    pinn_history = None
    nn_history = None

    if not args.compare:
        # ── Train PINN (far-field data + full-domain PDE) ────────────
        pinn_model = build_pinn(cfg, x_scaler, tip_xy)
        pinn_history = train_pinn_strain(pinn_model, cfg, data, x_colloc, bc)
        torch.save(pinn_model.state_dict(), pinn_path)
        print(f"\n[run_strain] PINN saved → {pinn_path}")

        # ── Train Baseline NN (far-field data only) ──────────────────
        if not args.pinn_only:
            baseline_model = build_baseline(cfg)
            nn_history = train_baseline_strain(baseline_model, cfg, data)
            torch.save(baseline_model.state_dict(), nn_path)
            print(f"[run_strain] Baseline saved → {nn_path}")
    else:
        print("[run_strain] Loading pre-trained models …")

    # ── Load models for comparison ───────────────────────────────────────
    pinn_model = build_pinn(cfg, x_scaler, tip_xy)
    pinn_model.load_state_dict(
        torch.load(pinn_path, map_location=cfg.device, weights_only=True)
    )

    baseline_model = build_baseline(cfg)
    baseline_model.load_state_dict(
        torch.load(nn_path, map_location=cfg.device, weights_only=True)
    )

    # ── Compare (test region = near-tip, unseen) ─────────────────────────
    results_dir = os.path.join(save_dir, "results_strain")
    os.makedirs(results_dir, exist_ok=True)
    compare_strain(
        pinn_model, baseline_model, cfg, data,
        pinn_history=pinn_history,
        baseline_history=nn_history,
        save_dir=results_dir,
    )

    print("\n[run_strain] Done ✓")


if __name__ == "__main__":
    main()
