"""
Data loading and collocation-point sampling for the PINN.

Crack tip is DETECTED from stress gradient — not hardcoded.
Spatial split: exclude (r≤0.5), test (0.5<r≤10), train (r>10).

Functions
---------
load_fem_data          – parse Abaqus CSV, detect tip, spatial split, normalise
generate_collocation   – interior points for the PDE residual loss
generate_boundary      – boundary points with outward normals for BC losses
"""

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from config import DEVICE, PINNConfig
from crack_tip import detect_crack_tip_from_gradient, print_crack_tip, crack_tip_xy


# ──────────────────────────────────────────────────────────────────────────────
# 1.  FEM data (sparse supervision) with gradient-based crack-tip detection
# ──────────────────────────────────────────────────────────────────────────────
def load_fem_data(
    cfg: PINNConfig,
) -> Dict[str, object]:
    """
    Load Abaqus CSV, auto-detect crack tip, apply spatial split.

    Crack tip is detected via maximum interior stress gradient.
    No hardcoded coordinates are used.

    Returns
    -------
    dict with keys:
        X_train, y_train  – far-field sparse supervision (scaled)
        X_test, y_test    – near-tip test data (scaled, NEVER trained on)
        X_full, y_full    – all nodes (scaled)
        x_scaler, y_scaler – fitted StandardScalers
        coords_raw        – (M, 2) unscaled coordinates
        vm_raw            – (M,) unscaled von Mises stress
        radii             – (M,) distance from detected crack tip
        train_mask, test_mask – boolean masks
        crack_tip         – full detection result dict
        tip_xy            – (x_tip, y_tip) tuple
    """
    path = cfg.data.csv_path
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    print(f"[data] Loading {path} ...")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()  # CSV has leading whitespace

    # ── Detect crack tip from stress gradient ────────────────────────────
    tip_info = detect_crack_tip_from_gradient(df, stress_col="S-Mises")
    print_crack_tip(tip_info)
    tip_xy = crack_tip_xy(tip_info)

    # ── Identify relevant columns ────────────────────────────────────────
    col_x, col_y, col_vm = None, None, None
    for c in df.columns:
        cl = c.strip().lower()
        if cl == "x":
            col_x = c
        elif cl == "y":
            col_y = c
        elif "mises" in cl:
            col_vm = c

    assert col_x and col_y and col_vm, (
        f"Could not find X / Y / Mises columns in {list(df.columns)}"
    )

    # ── Clean ─────────────────────────────────────────────────────────────
    for c in [col_x, col_y, col_vm]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=[col_x, col_y, col_vm]).reset_index(drop=True)

    # ── Filter to Z ≈ 0 slice (mid-plane) if Z column exists ────────────
    z_col = None
    for c in df.columns:
        if c.strip().lower() == "z":
            z_col = c
            break
    if z_col is not None:
        df[z_col] = pd.to_numeric(df[z_col], errors="coerce")
        df = df[df[z_col].abs() < 1e-3].reset_index(drop=True)
        print(f"[data] Filtered to Z ≈ 0 mid-plane: {len(df)} nodes")

    coords = df[[col_x, col_y]].values.astype(np.float32)
    stress = df[[col_vm]].values.astype(np.float32)
    vm_raw = stress.ravel()

    # ── Compute r from DETECTED crack tip ────────────────────────────────
    dx = coords[:, 0] - tip_xy[0]
    dy = coords[:, 1] - tip_xy[1]
    radii = np.sqrt(dx**2 + dy**2)

    r_train = cfg.data.r_train_min      # 10.0 mm default
    r_test_lo = cfg.data.r_test_min     # 0.5 mm default
    r_test_hi = cfg.data.r_test_max     # 10.0 mm default

    train_mask = radii > r_train                            # far-field
    test_mask = (radii > r_test_lo) & (radii <= r_test_hi)  # near-tip
    excl_mask = radii <= r_test_lo                           # singular core

    n_total = len(coords)
    print(f"[data] Total: {n_total}  |  "
          f"Train (r>{r_train}mm): {train_mask.sum()}  |  "
          f"Test ({r_test_lo}<r≤{r_test_hi}mm): {test_mask.sum()}  |  "
          f"Excluded (r≤{r_test_lo}mm): {excl_mask.sum()}")

    if test_mask.sum() == 0:
        print("[WARNING] No nodes in test region!")

    # ── Fit scalers on FULL dataset ──────────────────────────────────────
    x_scaler = StandardScaler().fit(coords)
    y_scaler = StandardScaler().fit(stress)

    X_full_scaled = x_scaler.transform(coords).astype(np.float32)
    y_full_scaled = y_scaler.transform(stress).astype(np.float32)

    # ── Sparse subsample from FAR-FIELD ONLY ─────────────────────────────
    rng = np.random.RandomState(cfg.data.random_seed)
    train_idx = np.where(train_mask)[0]
    n_train = max(1, int(len(train_idx) * cfg.data.fraction))
    chosen = rng.choice(train_idx, n_train, replace=False)

    print(f"[data] Sparse training: {n_train} points "
          f"({cfg.data.fraction*100:.0f}% of far-field)")

    dev = cfg.device
    return {
        # Training (far-field, sparse)
        "X_train": torch.tensor(X_full_scaled[chosen], dtype=torch.float32, device=dev),
        "y_train": torch.tensor(y_full_scaled[chosen], dtype=torch.float32, device=dev),
        # Test (near-tip, NEVER seen during training)
        "X_test": torch.tensor(X_full_scaled[test_mask], dtype=torch.float32, device=dev),
        "y_test": torch.tensor(y_full_scaled[test_mask], dtype=torch.float32, device=dev),
        # Full domain
        "X_full": torch.tensor(X_full_scaled, dtype=torch.float32, device=dev),
        "y_full": torch.tensor(y_full_scaled, dtype=torch.float32, device=dev),
        # Scalers
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        # Raw data
        "coords_raw": coords,
        "vm_raw": vm_raw,
        "radii": radii,
        "train_mask": train_mask,
        "test_mask": test_mask,
        # Detected crack tip (single source of truth)
        "crack_tip": tip_info,
        "tip_xy": tip_xy,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Collocation points (interior, for PDE residual)
# ──────────────────────────────────────────────────────────────────────────────
def generate_collocation_points(
    cfg: PINNConfig,
    x_scaler: StandardScaler,
) -> torch.Tensor:
    """
    Uniform random sampling inside the domain, returned in *scaled* coordinates
    so they can be fed directly to the model.

    Returns shape (N, 2) tensor on ``cfg.device`` with ``requires_grad=True``.
    """
    rng = np.random.RandomState(cfg.data.random_seed + 1)
    geo = cfg.geometry

    x = rng.uniform(geo.x_min, geo.x_max, cfg.data.n_collocation).astype(np.float32)
    y = rng.uniform(geo.y_min, geo.y_max, cfg.data.n_collocation).astype(np.float32)
    pts = np.stack([x, y], axis=1)

    pts_scaled = x_scaler.transform(pts).astype(np.float32)

    t = torch.tensor(pts_scaled, dtype=torch.float32, device=cfg.device)
    t.requires_grad_(True)
    return t


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Boundary points (for Dirichlet / Neumann BC losses)
# ──────────────────────────────────────────────────────────────────────────────
def generate_boundary_points(
    cfg: PINNConfig,
    x_scaler: StandardScaler,
) -> Dict[str, torch.Tensor]:
    """
    Sample points on each edge of the rectangular domain and return them
    together with the outward unit normal vectors.

    Returns
    -------
    dict with keys:
        x_bc  – (N_bc, 2)  scaled boundary coordinates  [requires_grad=True]
        n_bc  – (N_bc, 2)  outward normal vectors
    """
    geo = cfg.geometry
    n = cfg.data.n_boundary
    rng = np.random.RandomState(cfg.data.random_seed + 2)

    edges = []
    normals = []

    # Bottom edge: y = y_min, normal = (0, -1)
    x_b = rng.uniform(geo.x_min, geo.x_max, n).astype(np.float32)
    y_b = np.full(n, geo.y_min, dtype=np.float32)
    edges.append(np.stack([x_b, y_b], axis=1))
    normals.append(np.tile([0.0, -1.0], (n, 1)).astype(np.float32))

    # Top edge: y = y_max, normal = (0, +1)
    x_t = rng.uniform(geo.x_min, geo.x_max, n).astype(np.float32)
    y_t = np.full(n, geo.y_max, dtype=np.float32)
    edges.append(np.stack([x_t, y_t], axis=1))
    normals.append(np.tile([0.0, 1.0], (n, 1)).astype(np.float32))

    # Left edge: x = x_min, normal = (-1, 0)
    y_l = rng.uniform(geo.y_min, geo.y_max, n).astype(np.float32)
    x_l = np.full(n, geo.x_min, dtype=np.float32)
    edges.append(np.stack([x_l, y_l], axis=1))
    normals.append(np.tile([-1.0, 0.0], (n, 1)).astype(np.float32))

    # Right edge: x = x_max, normal = (+1, 0)
    y_r = rng.uniform(geo.y_min, geo.y_max, n).astype(np.float32)
    x_r = np.full(n, geo.x_max, dtype=np.float32)
    edges.append(np.stack([x_r, y_r], axis=1))
    normals.append(np.tile([1.0, 0.0], (n, 1)).astype(np.float32))

    pts = np.concatenate(edges, axis=0)
    nrm = np.concatenate(normals, axis=0)

    pts_scaled = x_scaler.transform(pts).astype(np.float32)

    x_bc = torch.tensor(pts_scaled, dtype=torch.float32, device=cfg.device)
    x_bc.requires_grad_(True)
    n_bc = torch.tensor(nrm, dtype=torch.float32, device=cfg.device)

    return {"x_bc": x_bc, "n_bc": n_bc}
