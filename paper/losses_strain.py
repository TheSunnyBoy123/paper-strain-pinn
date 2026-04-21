"""
Loss functions for the strain-based PINN with spatial-split experiment.

Changes from vanilla PINN:
  - PDE residual restricted to FAR-FIELD ONLY (r > r_pde_min)
    → prevents equilibrium loss from suppressing the crack-tip singularity
  - Asymptotic LEFM scaling loss added: σ_vm · √r ≈ const near tip
    → uses NO FEM data, pure physics constraint
  - Neumann loss removed (user decision)

Total PINN loss:
    L = w_PDE · L_PDE  +  w_data · L_strain  +  w_asy · L_asymptotic
"""

from typing import Dict, Tuple

import torch

from physics import (
    compute_pde_residuals,
    compute_strains,
    compute_stresses,
    compute_von_mises,
)


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Strain data loss (autodiff strains vs FEM strains, far-field only)
# ──────────────────────────────────────────────────────────────────────────────
def pinn_strain_loss(
    model,
    x_data: torch.Tensor,
    strain_target: torch.Tensor,
    strain_mean: torch.Tensor,
    strain_std: torch.Tensor,
    E: float,
    nu: float,
    plane: str = "stress",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """MSE between PINN-derived strains and FEM strains (scaled space)."""
    u, v = model(x_data)
    eps_xx, eps_yy, eps_xy = compute_strains(u, v, x_data, model.x_std)

    eps_pred = torch.cat([eps_xx, eps_yy], dim=1)  # (N, 2)
    eps_scaled = (eps_pred - strain_mean) / (strain_std + 1e-10)

    loss = torch.mean((eps_scaled - strain_target) ** 2)
    return loss, {"strain_mse": loss.detach().item()}


# ──────────────────────────────────────────────────────────────────────────────
# 2.  PDE residual loss — FAR-FIELD ONLY (r > r_pde_min)
# ──────────────────────────────────────────────────────────────────────────────
def pde_loss(
    model,
    x_colloc: torch.Tensor,
    E: float,
    nu: float,
    tip: torch.Tensor,
    x_mean: torch.Tensor,
    x_std_phys: torch.Tensor,
    r_pde_min: float = 2.0,
    plane: str = "stress",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    r"""Equilibrium ∇·σ = 0, enforced ONLY at collocation points with r > r_pde_min.

    This prevents the PDE loss from fighting the 1/√r singularity near the
    crack tip, which would otherwise flatten the stress field and destroy
    the asymptotic structure the Williams enrichment provides.
    """
    # Un-scale collocation points to physical coords for distance calc
    x_phys = x_colloc.detach() * x_std_phys + x_mean
    dx = x_phys[:, 0] - tip[0]
    dy = x_phys[:, 1] - tip[1]
    r = torch.sqrt(dx ** 2 + dy ** 2)
    far_mask = r > r_pde_min

    n_far = far_mask.sum().item()
    if n_far == 0:
        zero = torch.tensor(0.0, device=x_colloc.device, requires_grad=True)
        return zero, {"R1_rms": 0.0, "R2_rms": 0.0, "n_pde_pts": 0}

    x_far = x_colloc[far_mask].clone().detach().requires_grad_(True)

    u, v = model(x_far)
    eps_xx, eps_yy, eps_xy = compute_strains(u, v, x_far, model.x_std)
    sig_xx, sig_yy, sig_xy = compute_stresses(eps_xx, eps_yy, eps_xy, E, nu, plane)
    R1, R2 = compute_pde_residuals(sig_xx, sig_yy, sig_xy, x_far, model.x_std)

    loss = torch.mean(R1 ** 2 + R2 ** 2)
    return loss, {
        "R1_rms": R1.detach().pow(2).mean().sqrt().item(),
        "R2_rms": R2.detach().pow(2).mean().sqrt().item(),
        "n_pde_pts": n_far,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Asymptotic LEFM scaling loss: σ_vm(r) · √r ≈ constant
#     Uses NO FEM data — pure physics constraint
# ──────────────────────────────────────────────────────────────────────────────
def asymptotic_loss(
    model,
    x_colloc: torch.Tensor,
    E: float,
    nu: float,
    tip: torch.Tensor,
    x_mean: torch.Tensor,
    x_std_phys: torch.Tensor,
    r_min: float = 0.5,
    r_max: float = 5.0,
    plane: str = "stress",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    r"""Enforce Williams asymptotic form: σ_vm · √r ≈ const near the crack tip.

    For LEFM Mode-I, all stress components scale as K_I / √(2πr), so
    σ_vm(r) ∝ 1/√r.  Therefore q = σ_vm · √r should be approximately
    constant in the near-tip annulus.  Minimising Var(q) enforces this
    relationship without using ANY FEM stress data.

    Only evaluated at collocation points within r_min < r < r_max.
    """
    x_phys = x_colloc.detach() * x_std_phys + x_mean
    dx = x_phys[:, 0] - tip[0]
    dy = x_phys[:, 1] - tip[1]
    r = torch.sqrt(dx ** 2 + dy ** 2)
    mask = (r > r_min) & (r < r_max)

    n_pts = mask.sum().item()
    if n_pts < 2:
        zero = torch.tensor(0.0, device=x_colloc.device, requires_grad=True)
        return zero, {"asy_var": 0.0, "n_asy_pts": 0}

    x_near = x_colloc[mask].clone().detach().requires_grad_(True)
    r_near = r[mask].detach()  # physical r values

    u, v = model(x_near)
    eps_xx, eps_yy, eps_xy = compute_strains(u, v, x_near, model.x_std)
    sig_xx, sig_yy, sig_xy = compute_stresses(eps_xx, eps_yy, eps_xy, E, nu, plane)
    vm = compute_von_mises(sig_xx, sig_yy, sig_xy)

    # q = σ_vm · √r  should be constant if σ ∝ 1/√r
    sqrt_r = torch.sqrt(r_near).unsqueeze(1)
    q = vm * sqrt_r

    loss = torch.var(q)
    return loss, {
        "asy_var": loss.detach().item(),
        "asy_q_mean": q.detach().mean().item(),
        "n_asy_pts": n_pts,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Total PINN loss
# ──────────────────────────────────────────────────────────────────────────────
def total_pinn_loss(
    model,
    x_data: torch.Tensor,
    strain_target: torch.Tensor,
    x_colloc: torch.Tensor,
    E: float,
    nu: float,
    strain_mean: torch.Tensor,
    strain_std: torch.Tensor,
    weights,
    tip: torch.Tensor,
    x_mean: torch.Tensor,
    x_std_phys: torch.Tensor,
    plane: str = "stress",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """L = w_PDE · L_PDE(far-field) + w_data · L_strain + w_asy · L_asymptotic"""
    diag: Dict[str, float] = {}

    # PDE: far-field only (r > r_pde_min)
    l_pde, d = pde_loss(
        model, x_colloc, E, nu, tip, x_mean, x_std_phys,
        r_pde_min=weights.r_pde_min, plane=plane,
    )
    diag.update(d)
    diag["L_PDE"] = l_pde.detach().item()

    # Strain data loss (far-field supervision)
    l_strain, d = pinn_strain_loss(
        model, x_data, strain_target, strain_mean, strain_std, E, nu, plane,
    )
    diag.update(d)
    diag["L_strain"] = l_strain.detach().item()

    # Asymptotic LEFM scaling loss (pure physics, no FEM data)
    l_asy, d = asymptotic_loss(
        model, x_colloc, E, nu, tip, x_mean, x_std_phys,
        r_min=weights.r_asy_min, r_max=weights.r_asy_max, plane=plane,
    )
    diag.update(d)
    diag["L_asy"] = l_asy.detach().item()

    loss = (weights.w_PDE * l_pde
            + weights.w_data * l_strain
            + weights.w_asy * l_asy)

    diag["loss_total"] = loss.detach().item()
    return loss, diag


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Baseline NN strain loss (no physics)
# ──────────────────────────────────────────────────────────────────────────────
def baseline_strain_loss(
    model,
    x_data: torch.Tensor,
    strain_target: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """MSE between directly-predicted and FEM strains (both scaled)."""
    pred = model(x_data)
    loss = torch.mean((pred - strain_target) ** 2)
    return loss, {"strain_mse": loss.detach().item()}
