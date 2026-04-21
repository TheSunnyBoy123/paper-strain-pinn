"""
Neural-network architectures for the PINN and the data-driven baseline.

Classes
-------
Swish          – smooth activation  x · σ(x)
EnrichedPINN   – displacement-predicting network + Williams Mode-I enrichment
BaselineNN     – pure data-driven von-Mises stress predictor (same capacity)
"""

import math

import numpy as np
import torch
import torch.nn as nn

from config import DEVICE


# ──────────────────────────────────────────────────────────────────────────────
# Activation
# ──────────────────────────────────────────────────────────────────────────────
class Swish(nn.Module):
    """Swish / SiLU activation:  f(x) = x · sigmoid(x).

    Preferred over ReLU / Tanh for PINNs due to its infinite differentiability
    and non-vanishing second-order derivatives, which is critical because the
    PDE loss involves second-order spatial derivatives of the network output.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


# ──────────────────────────────────────────────────────────────────────────────
# Williams Mode-I crack-tip enrichment
# ──────────────────────────────────────────────────────────────────────────────
def _polar_from_tip(
    x_phys: torch.Tensor,
    tip: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert Cartesian coordinates to polar (r, θ) centred at the crack tip.

    A small ε is added to r to avoid division by zero in the enrichment.
    """
    dx = x_phys[:, 0] - tip[0]
    dy = x_phys[:, 1] - tip[1]
    r = torch.sqrt(dx ** 2 + dy ** 2 + 1e-10)
    theta = torch.atan2(dy, dx)
    return r.unsqueeze(1), theta.unsqueeze(1)  # (N, 1) each


def williams_mode_I(
    r: torch.Tensor,
    theta: torch.Tensor,
    K_I: torch.Tensor,
    mu: float,
    kappa: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Asymptotic displacement field around a Mode-I crack tip (Williams, 1957).

    .. math::
        u_{\mathrm{tip}} = \frac{K_I}{2\mu}\,\sqrt{\frac{r}{2\pi}}\,
                           (\kappa - \cos\theta)\,\cos\frac{\theta}{2}

        v_{\mathrm{tip}} = \frac{K_I}{2\mu}\,\sqrt{\frac{r}{2\pi}}\,
                           (\kappa - \cos\theta)\,\sin\frac{\theta}{2}

    Parameters
    ----------
    r, theta : (N, 1) tensors — polar coordinates from crack tip.
    K_I      : scalar learnable parameter (stress intensity factor).
    mu       : shear modulus.
    kappa    : Kolosov constant (3 − ν)/(1 + ν) for plane stress.

    Returns
    -------
    u_tip, v_tip : (N, 1) tensors.
    """
    factor = (K_I / (2.0 * mu)) * torch.sqrt(r / (2.0 * math.pi))
    cos_half = torch.cos(theta / 2.0)
    sin_half = torch.sin(theta / 2.0)
    kappa_minus_cos = kappa - torch.cos(theta)

    u_tip = factor * kappa_minus_cos * cos_half
    v_tip = factor * kappa_minus_cos * sin_half
    return u_tip, v_tip


# ──────────────────────────────────────────────────────────────────────────────
# Enriched PINN (displacement-based)
# ──────────────────────────────────────────────────────────────────────────────
class EnrichedPINN(nn.Module):
    """Physics-informed network with Williams crack-tip enrichment.

    The network predicts *smooth* displacement corrections (u_NN, v_NN).
    The total displacement is

        u(x, y) = u_NN(x, y) + u_tip(r, θ; K_I)
        v(x, y) = v_NN(x, y) + v_tip(r, θ; K_I)

    so that the singular ∼ 1/√r stress behaviour near the crack tip is
    captured analytically, while the neural network handles the smooth
    remainder.  Stress is *never* directly predicted — it is obtained
    exclusively by automatic differentiation of the displacement field
    through the constitutive law (see ``physics.py``).
    """

    def __init__(
        self,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        mu: float,
        kappa: float,
        hidden_dim: int = 128,
        num_hidden_layers: int = 4,
        tip_coords: tuple[float, float] = (60.0, 50.0),
        K_I_init: float = 300.0,
    ):
        super().__init__()

        # ── Normalisation constants (buffers → moved with .to(device)) ───
        self.register_buffer("x_mean", torch.tensor(x_mean, dtype=torch.float32))
        self.register_buffer("x_std", torch.tensor(x_std, dtype=torch.float32))
        self.register_buffer("tip", torch.tensor(tip_coords, dtype=torch.float32))

        self.mu = mu
        self.kappa = kappa

        # ── Build MLP ────────────────────────────────────────────────────
        layers: list[nn.Module] = [nn.Linear(2, hidden_dim), Swish()]
        for _ in range(num_hidden_layers):
            layers += [nn.Linear(hidden_dim, hidden_dim), Swish()]
        layers.append(nn.Linear(hidden_dim, 2))
        self.net = nn.Sequential(*layers)

        # Zero-initialise last layer → initial output is pure enrichment
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

        # ── Learnable stress-intensity factor ────────────────────────────
        self.K_I = nn.Parameter(torch.tensor(K_I_init, dtype=torch.float32))

    # ------------------------------------------------------------------
    def forward(
        self, x_scaled: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x_scaled : (N, 2) tensor of *normalised* coordinates.

        Returns
        -------
        u, v : (N, 1) displacement components (physical scale).
        """
        # Neural-network part
        uv_nn = self.net(x_scaled)  # (N, 2)

        # Un-scale to physical coordinates for the enrichment
        x_phys = x_scaled * self.x_std + self.x_mean
        r, theta = _polar_from_tip(x_phys, self.tip)

        u_tip, v_tip = williams_mode_I(r, theta, self.K_I, self.mu, self.kappa)

        u = uv_nn[:, 0:1] + u_tip
        v = uv_nn[:, 1:2] + v_tip
        return u, v


# ──────────────────────────────────────────────────────────────────────────────
# Baseline data-driven NN (same capacity, no physics)
# ──────────────────────────────────────────────────────────────────────────────
class BaselineNN(nn.Module):
    """Pure data-driven neural network that directly predicts scaled σ_vm.

    Architecture is deliberately matched to :class:`EnrichedPINN` (same
    width, depth, and activation) so that any performance gap is
    attributable solely to the physics constraints and enrichment, not
    to network capacity.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_hidden_layers: int = 4,
    ):
        super().__init__()

        layers: list[nn.Module] = [nn.Linear(2, hidden_dim), Swish()]
        for _ in range(num_hidden_layers):
            layers += [nn.Linear(hidden_dim, hidden_dim), Swish()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_scaled: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x_scaled : (N, 2) normalised coordinates.

        Returns
        -------
        sigma_vm_scaled : (N, 1) predicted (scaled) von-Mises stress.
        """
        return self.net(x_scaled)
    