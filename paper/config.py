"""
Configuration for Physics-Informed Neural Network (PINN) — Stress Field Reconstruction.

All material, geometric, network, and training parameters are centralised here.
Modify this file to adapt to different specimens or loading conditions.
"""

import math
from dataclasses import dataclass, field
from typing import Tuple

import torch

# ──────────────────────────────────────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class MaterialConfig:
    """Linear-elastic material constants (SI-consistent: MPa, mm)."""

    E: float = 76_000.0          # Young's modulus [MPa]
    nu: float = 0.33             # Poisson's ratio [-]

    # ── plane assumption ─────────────────────────────────────────────────
    # "stress" → plane stress  |  "strain" → plane strain
    plane: str = "stress"

    # ── derived constants (computed in __post_init__) ────────────────────
    mu: float = field(init=False)
    kappa: float = field(init=False)

    def __post_init__(self):
        self.mu = self.E / (2.0 * (1.0 + self.nu))
        if self.plane == "stress":
            self.kappa = (3.0 - self.nu) / (1.0 + self.nu)
        elif self.plane == "strain":
            self.kappa = 3.0 - 4.0 * self.nu
        else:
            raise ValueError(f"plane must be 'stress' or 'strain', got '{self.plane}'")


@dataclass
class GeometryConfig:
    """Crack / domain geometry."""

    # DEPRECATED: crack_tip is now auto-detected from FEM stress gradient
    # via crack_tip.py — this value is NOT used anywhere in the pipeline.
    # Kept for backward compatibility only.
    crack_tip: Tuple[float, float] = (60.0, 50.0)  # UNUSED — see crack_tip.py

    # Rectangular domain bounds [mm]
    x_min: float = 0.0
    x_max: float = 100.0
    y_min: float = 0.0
    y_max: float = 100.0


@dataclass
class NetworkConfig:
    """Neural-network architecture hyper-parameters."""

    input_dim: int = 2           # (x, y)
    output_dim: int = 2          # (u, v) displacements
    hidden_dim: int = 128
    num_hidden_layers: int = 4   # number of hidden layers
    K_I_init: float = 300.0      # initial guess for the SIF [MPa·√mm]


@dataclass
class TrainingConfig:
    """Optimiser / scheduler settings."""

    # ── Phase 1: Adam ────────────────────────────────────────────────────
    adam_epochs: int = 500
    adam_lr_net: float = 1e-3
    adam_lr_KI: float = 1e-1
    batch_size: int = 2048

    # ── Phase 2: L-BFGS ─────────────────────────────────────────────────
    lbfgs_max_iter: int = 1000
    lbfgs_max_eval: int = 1000
    lbfgs_lr: float = 1.0
    lbfgs_history_size: int = 50
    lbfgs_tolerance_grad: float = 1e-7

    # ── Baseline NN training ─────────────────────────────────────────────
    baseline_epochs: int = 1000
    baseline_lr: float = 1e-3
    baseline_patience: int = 200   # early-stopping patience


@dataclass
class LossWeights:
    """
    Relative importance of each loss term.

    w_PDE   – equilibrium residual at far-field collocation points (r > r_pde_min)
    w_data  – sparse FEM supervision (strains)
    w_asy   – asymptotic LEFM scaling: σ_vm · √r ≈ const near crack tip

    Higher w_data helps anchor the displacement field to the FEM data;
    higher w_PDE regularises the solution toward physical equilibrium;
    w_asy enforces 1/√r singularity structure near the crack tip.
    """

    w_PDE: float = 1.0
    w_data: float = 10.0
    w_asy: float = 1.0              # asymptotic LEFM scaling loss
    r_pde_min: float = 2.0          # PDE only for r > this (mm)
    r_asy_min: float = 0.5          # asymptotic loss: r > this (mm)
    r_asy_max: float = 5.0          # asymptotic loss: r < this (mm)


@dataclass
class DataConfig:
    """Data loading / sampling."""

    csv_path: str = "data.csv"
    fraction: float = 0.05          # 5 % sparse supervision
    n_collocation: int = 10_000     # interior PDE residual points
    n_boundary: int = 2_000         # boundary points per edge
    random_seed: int = 42

    # ── Spatial train/test split (distance from crack tip, mm) ───────────
    r_train_min: float = 10.0       # train ONLY on r > this (far-field)
    r_test_min: float = 0.5         # exclude r ≤ this (FEM singularity)
    r_test_max: float = 10.0        # test on r_test_min < r ≤ this


# ──────────────────────────────────────────────────────────────────────────────
# Convenience: aggregate config
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class PINNConfig:
    material: MaterialConfig = field(default_factory=MaterialConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    weights: LossWeights = field(default_factory=LossWeights)
    data: DataConfig = field(default_factory=DataConfig)
    device: torch.device = DEVICE


def get_default_config() -> PINNConfig:
    """Return the default configuration for the cracked-plate PINN."""
    return PINNConfig()
