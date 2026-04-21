"""
Training loops for the strain-based pipeline with spatial split.

PINN: Adam + L-BFGS, supervised on far-field strains + far-field PDE + asymptotic loss.
Baseline: Adam with early stopping, supervised on far-field strains only.
"""

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from config import DEVICE, PINNConfig
from losses_strain import baseline_strain_loss, total_pinn_loss


# ──────────────────────────────────────────────────────────────────────────────
# PINN Training (far-field strain + far-field PDE + asymptotic LEFM)
# ──────────────────────────────────────────────────────────────────────────────
def train_pinn_strain(
    model: nn.Module,
    cfg: PINNConfig,
    data: Dict,
    x_colloc: torch.Tensor,
    bc: Dict,
) -> Dict[str, List[float]]:
    """Train the Enriched PINN.

    Data supervision: far-field strains only (r > 10 mm).
    PDE residual: far-field only (r > r_pde_min, default 2 mm).
    Asymptotic loss: σ_vm·√r ≈ const (0.5 < r < 5 mm), NO FEM data.
    """
    tc = cfg.training
    wt = cfg.weights
    mat = cfg.material

    X_train = data["X_train"]
    strain_train = data["strain_train"]

    strain_mean = torch.tensor(
        data["strain_scaler"].mean_, dtype=torch.float32, device=cfg.device
    )
    strain_std = torch.tensor(
        np.sqrt(data["strain_scaler"].var_), dtype=torch.float32, device=cfg.device
    )

    # Crack-tip and scaler info for PDE/asymptotic filtering
    tip = torch.tensor(cfg.geometry.crack_tip, dtype=torch.float32, device=cfg.device)
    x_mean = torch.tensor(
        data["x_scaler"].mean_, dtype=torch.float32, device=cfg.device
    )
    x_std_phys = torch.tensor(
        np.sqrt(data["x_scaler"].var_), dtype=torch.float32, device=cfg.device
    )

    history: Dict[str, List[float]] = {
        "loss_total": [], "L_PDE": [], "L_strain": [], "L_asy": [], "K_I": [],
    }

    # ── Phase 1: Adam ────────────────────────────────────────────────────
    optimizer = optim.Adam([
        {"params": model.net.parameters(), "lr": tc.adam_lr_net},
        {"params": [model.K_I],            "lr": tc.adam_lr_KI},
    ])

    dataset = TensorDataset(X_train, strain_train)
    loader = DataLoader(dataset, batch_size=tc.batch_size, shuffle=True)

    print("=" * 65)
    print("Phase 1: Adam — PINN (far-field strain + far-field PDE + asymptotic)")
    print("=" * 65)

    for epoch in range(1, tc.adam_epochs + 1):
        model.train()
        for xb, sb in loader:
            xb = xb.clone().detach().requires_grad_(True)

            loss, diag = total_pinn_loss(
                model, xb, sb, x_colloc,
                mat.E, mat.nu, strain_mean, strain_std, wt,
                tip, x_mean, x_std_phys, mat.plane,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        history["loss_total"].append(diag["loss_total"])
        history["L_PDE"].append(diag["L_PDE"])
        history["L_strain"].append(diag["L_strain"])
        history["L_asy"].append(diag.get("L_asy", 0.0))
        history["K_I"].append(model.K_I.item())

        if epoch % 50 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d} | Total {diag['loss_total']:.5f} | "
                  f"PDE {diag['L_PDE']:.5f} | Strain {diag['L_strain']:.5f} | "
                  f"Asy {diag.get('L_asy', 0):.5f} | K_I {model.K_I.item():.2f}")

    # ── Phase 2: L-BFGS ─────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("Phase 2: L-BFGS — full-batch fine-tuning")
    print("=" * 65)

    optimizer_lbfgs = optim.LBFGS(
        model.parameters(),
        lr=tc.lbfgs_lr,
        max_iter=tc.lbfgs_max_iter,
        max_eval=tc.lbfgs_max_eval,
        tolerance_grad=tc.lbfgs_tolerance_grad,
        history_size=tc.lbfgs_history_size,
    )

    X_full_train = X_train.clone().detach().requires_grad_(True)
    strain_full_train = strain_train

    iter_count = [0]

    def closure():
        optimizer_lbfgs.zero_grad()
        loss, diag = total_pinn_loss(
            model, X_full_train, strain_full_train, x_colloc,
            mat.E, mat.nu, strain_mean, strain_std, wt,
            tip, x_mean, x_std_phys, mat.plane,
        )
        loss.backward()

        iter_count[0] += 1
        if iter_count[0] % 100 == 0:
            print(f"  L-BFGS iter {iter_count[0]:4d} | "
                  f"Total {diag['loss_total']:.6f} | "
                  f"Asy {diag.get('L_asy', 0):.6f} | "
                  f"K_I {model.K_I.item():.2f}")

        history["loss_total"].append(diag["loss_total"])
        history["L_PDE"].append(diag["L_PDE"])
        history["L_strain"].append(diag["L_strain"])
        history["L_asy"].append(diag.get("L_asy", 0.0))
        history["K_I"].append(model.K_I.item())

        return loss

    optimizer_lbfgs.step(closure)

    final = closure()
    print(f"\n  Final loss : {final.item():.6f}")
    print(f"  Learned K_I: {model.K_I.item():.4f}")

    return history


# ──────────────────────────────────────────────────────────────────────────────
# Baseline NN Training (strain supervision only, no physics)
# ──────────────────────────────────────────────────────────────────────────────
def train_baseline_strain(
    model: nn.Module,
    cfg: PINNConfig,
    data: Dict,
) -> Dict[str, List[float]]:
    """Train the BaselineStrainNN on far-field FEM strains only."""
    tc = cfg.training

    X_train = data["X_train"]
    strain_train = data["strain_train"]

    optimizer = optim.Adam(model.parameters(), lr=tc.baseline_lr)

    dataset = TensorDataset(X_train, strain_train)
    loader = DataLoader(dataset, batch_size=tc.batch_size, shuffle=True)

    history: Dict[str, List[float]] = {"loss": []}
    best_loss = float("inf")
    patience_counter = 0
    best_state = None

    print("=" * 65)
    print("Baseline NN: Adam — far-field strain-only training")
    print("=" * 65)

    for epoch in range(1, tc.baseline_epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_samples = 0

        for xb, sb in loader:
            loss, _ = baseline_strain_loss(model, xb, sb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
            n_samples += xb.size(0)

        epoch_loss /= max(n_samples, 1)
        history["loss"].append(epoch_loss)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= tc.baseline_patience:
                print(f"  Early stopping at epoch {epoch}")
                break

        if epoch % 100 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d} | Loss {epoch_loss:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  Best loss: {best_loss:.6f}")
    return history
