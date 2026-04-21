"""
Continuum-mechanics computations: strains, stresses, PDE residuals, von Mises.

Every spatial derivative is computed with ``torch.autograd.grad`` and
``create_graph=True`` so that higher-order derivatives (needed for the PDE
residual) are available and the entire loss graph remains differentiable.

Constitutive law
~~~~~~~~~~~~~~~~
Plane stress (default):

    σ_xx = E/(1 − ν²) (ε_xx + ν ε_yy)
    σ_yy = E/(1 − ν²) (ε_yy + ν ε_xx)
    σ_xy = E/(1 + ν)   ε_xy            =  2 μ ε_xy

Plane strain:

    σ_xx = E/((1+ν)(1−2ν)) [(1−ν) ε_xx + ν ε_yy]
    σ_yy = E/((1+ν)(1−2ν)) [ν ε_xx + (1−ν) ε_yy]
    σ_xy = E/(1+ν)          ε_xy
"""

from typing import Tuple

import torch


# ──────────────────────────────────────────────────────────────────────────────
# Spatial derivative helper
# ──────────────────────────────────────────────────────────────────────────────
def _grad(
    y: torch.Tensor,
    x: torch.Tensor,
    create_graph: bool = True,
) -> torch.Tensor:
    """∂y/∂x with shape preservation.  ``x`` must have ``requires_grad=True``."""
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=True,
    )[0]


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Strain tensor  ε(u, v)
# ──────────────────────────────────────────────────────────────────────────────
def compute_strains(
    u: torch.Tensor,
    v: torch.Tensor,
    x_scaled: torch.Tensor,
    x_std: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Compute the infinitesimal strain components from displacements.

    Because the network operates on *scaled* inputs, the raw gradients must be
    divided by the standard deviation of each coordinate direction to recover
    physical strains:

    .. math::
        \varepsilon_{xx} = \frac{1}{\sigma_x}\,\frac{\partial u}{\partial \tilde x},
        \quad
        \varepsilon_{yy} = \frac{1}{\sigma_y}\,\frac{\partial v}{\partial \tilde y},
        \quad
        \varepsilon_{xy} = \frac{1}{2}\!\left(
            \frac{1}{\sigma_y}\frac{\partial u}{\partial \tilde y}
            + \frac{1}{\sigma_x}\frac{\partial v}{\partial \tilde x}
        \right)

    Parameters
    ----------
    u, v     : (N, 1) displacement components.
    x_scaled : (N, 2) normalised coordinates (must have ``requires_grad``).
    x_std    : (2,) standard deviations of x and y.

    Returns
    -------
    eps_xx, eps_yy, eps_xy : (N, 1) strain components.
    """
    grads_u = _grad(u, x_scaled)  # (N, 2): [∂u/∂x̃, ∂u/∂ỹ]
    grads_v = _grad(v, x_scaled)  # (N, 2): [∂v/∂x̃, ∂v/∂ỹ]

    du_dx = grads_u[:, 0:1] / x_std[0]
    du_dy = grads_u[:, 1:2] / x_std[1]
    dv_dx = grads_v[:, 0:1] / x_std[0]
    dv_dy = grads_v[:, 1:2] / x_std[1]

    eps_xx = du_dx
    eps_yy = dv_dy
    eps_xy = 0.5 * (du_dy + dv_dx)

    return eps_xx, eps_yy, eps_xy


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Stress tensor  σ(ε)
# ──────────────────────────────────────────────────────────────────────────────
def compute_stresses(
    eps_xx: torch.Tensor,
    eps_yy: torch.Tensor,
    eps_xy: torch.Tensor,
    E: float,
    nu: float,
    plane: str = "stress",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the linear-elastic constitutive law (Hooke's law).

    Parameters
    ----------
    eps_xx, eps_yy, eps_xy : (N, 1) strain components.
    E    : Young's modulus.
    nu   : Poisson's ratio.
    plane : ``"stress"`` or ``"strain"``.

    Returns
    -------
    sig_xx, sig_yy, sig_xy : (N, 1) stress components [same units as E].
    """
    if plane == "stress":
        C = E / (1.0 - nu ** 2)
        sig_xx = C * (eps_xx + nu * eps_yy)
        sig_yy = C * (eps_yy + nu * eps_xx)
    elif plane == "strain":
        C = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        sig_xx = C * ((1.0 - nu) * eps_xx + nu * eps_yy)
        sig_yy = C * (nu * eps_xx + (1.0 - nu) * eps_yy)
    else:
        raise ValueError(f"plane must be 'stress' or 'strain', got '{plane}'")

    sig_xy = E / (1.0 + nu) * eps_xy  # = 2 μ ε_xy
    return sig_xx, sig_yy, sig_xy


# ──────────────────────────────────────────────────────────────────────────────
# 3.  PDE residuals  ∇·σ = 0
# ──────────────────────────────────────────────────────────────────────────────
def compute_pde_residuals(
    sig_xx: torch.Tensor,
    sig_yy: torch.Tensor,
    sig_xy: torch.Tensor,
    x_scaled: torch.Tensor,
    x_std: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Equilibrium residuals (body forces neglected):

    .. math::
        R_1 = \frac{\partial \sigma_{xx}}{\partial x}
            + \frac{\partial \sigma_{xy}}{\partial y} = 0

        R_2 = \frac{\partial \sigma_{xy}}{\partial x}
            + \frac{\partial \sigma_{yy}}{\partial y} = 0

    Returns
    -------
    R1, R2 : (N, 1) residual tensors.
    """
    # Derivatives of σ_xx w.r.t. scaled coords
    grad_sig_xx = _grad(sig_xx, x_scaled)
    dsig_xx_dx = grad_sig_xx[:, 0:1] / x_std[0]
    # ∂σ_xy/∂y
    grad_sig_xy_for_R1 = _grad(sig_xy, x_scaled)
    dsig_xy_dy = grad_sig_xy_for_R1[:, 1:2] / x_std[1]

    R1 = dsig_xx_dx + dsig_xy_dy

    # ∂σ_xy/∂x  (reuse the gradient already computed)
    dsig_xy_dx = grad_sig_xy_for_R1[:, 0:1] / x_std[0]
    # ∂σ_yy/∂y
    grad_sig_yy = _grad(sig_yy, x_scaled)
    dsig_yy_dy = grad_sig_yy[:, 1:2] / x_std[1]

    R2 = dsig_xy_dx + dsig_yy_dy

    return R1, R2


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Von Mises equivalent stress
# ──────────────────────────────────────────────────────────────────────────────
def compute_von_mises(
    sig_xx: torch.Tensor,
    sig_yy: torch.Tensor,
    sig_xy: torch.Tensor,
) -> torch.Tensor:
    r"""2-D von Mises equivalent stress:

    .. math::
        \sigma_\mathrm{vm} = \sqrt{
            \sigma_{xx}^2 - \sigma_{xx}\sigma_{yy}
            + \sigma_{yy}^2 + 3\,\sigma_{xy}^2
        }

    A small ε is added under the square root for numerical stability.
    """
    return torch.sqrt(
        sig_xx ** 2
        - sig_xx * sig_yy
        + sig_yy ** 2
        + 3.0 * sig_xy ** 2
        + 1e-8
    )


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Convenience: full forward pass  (x_scaled) → σ_vm
# ──────────────────────────────────────────────────────────────────────────────
def forward_stress(model, x_scaled, E, nu, plane="stress"):
    """Run the model and return all stress quantities.

    Returns
    -------
    dict with keys: u, v, eps_xx, eps_yy, eps_xy,
                    sig_xx, sig_yy, sig_xy, vm
    """
    u, v = model(x_scaled)
    eps_xx, eps_yy, eps_xy = compute_strains(u, v, x_scaled, model.x_std)
    sig_xx, sig_yy, sig_xy = compute_stresses(eps_xx, eps_yy, eps_xy, E, nu, plane)
    vm = compute_von_mises(sig_xx, sig_yy, sig_xy)
    return {
        "u": u, "v": v,
        "eps_xx": eps_xx, "eps_yy": eps_yy, "eps_xy": eps_xy,
        "sig_xx": sig_xx, "sig_yy": sig_yy, "sig_xy": sig_xy,
        "vm": vm,
    }
