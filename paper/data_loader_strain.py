"""
Data loading with spatial train/test split for the strain-based PINN.

Crack tip is detected via gradient-based method (crack_tip.py).
NO hardcoded crack-tip coordinates.

Spatial split based on distance from DETECTED crack tip:
  - **Exclude**: r ≤ 0.5 mm   (FEM singularity / mesh-dependent)
  - **Test**:    0.5 < r ≤ 10 mm  (near-tip, NEVER seen during training)
  - **Train**:   r > 10 mm    (far-field only)
"""

import os
from typing import Dict

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from config import DEVICE, PINNConfig
from crack_tip import detect_crack_tip_from_gradient, print_crack_tip, crack_tip_xy

# Re-export collocation/boundary generators
from data_loader import generate_boundary_points, generate_collocation_points


def _crack_tip_distance(coords: np.ndarray, tip_xy) -> np.ndarray:
    """Euclidean distance from each node to the crack tip (2D)."""
    dx = coords[:, 0] - tip_xy[0]
    dy = coords[:, 1] - tip_xy[1]
    return np.sqrt(dx ** 2 + dy ** 2)


def load_fem_strain_data(cfg: PINNConfig) -> Dict[str, object]:
    """
    Load FEM strains with spatial train/test split.

    Crack-tip is DETECTED from stress gradient — not hardcoded.

    Returns
    -------
    dict with keys:
        X_train, strain_train     – far-field (sparse) supervision
        X_test, strain_test       – near-tip (unseen) evaluation
        X_full, strain_full       – all nodes
        x_scaler, strain_scaler   – fitted scalers
        strains_raw, coords_raw   – unscaled
        radii, train_mask, test_mask
        crack_tip                 – detected tip dict
        tip_xy                    – (x_tip, y_tip) tuple
        vm_raw                    – von Mises stress (unscaled)
    """
    path = cfg.data.csv_path
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")

    print(f"[data_strain] Loading {path} ...")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # ── Detect crack tip from stress gradient ────────────────────────────
    tip_info = detect_crack_tip_from_gradient(df, stress_col="S-Mises")
    print_crack_tip(tip_info)
    tip_xy = crack_tip_xy(tip_info)

    # ── Identify columns ─────────────────────────────────────────────────
    col_x = col_y = col_e11 = col_e22 = col_vm = None
    for c in df.columns:
        cl = c.strip().lower()
        if cl == "x":       col_x = c
        elif cl == "y":     col_y = c
        elif cl == "e-e11": col_e11 = c
        elif cl == "e-e22": col_e22 = c
        elif "mises" in cl: col_vm = c

    assert col_x and col_y and col_e11 and col_e22, \
        f"Missing columns. Found: {list(df.columns)}"

    # ── Clean + Z-filter ─────────────────────────────────────────────────
    needed = [col_x, col_y, col_e11, col_e22]
    if col_vm:
        needed.append(col_vm)
    for c in needed:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=needed).reset_index(drop=True)

    z_col = next((c for c in df.columns if c.strip().lower() == "z"), None)
    if z_col is not None:
        df[z_col] = pd.to_numeric(df[z_col], errors="coerce")
        df = df[df[z_col].abs() < 1e-3].reset_index(drop=True)
        print(f"[data_strain] Filtered to Z ≈ 0: {len(df)} nodes")

    coords = df[[col_x, col_y]].values.astype(np.float32)
    strains = df[[col_e11, col_e22]].values.astype(np.float32)
    vm_raw = df[[col_vm]].values.astype(np.float32).ravel() if col_vm else None

    # ── Compute r from DETECTED crack tip ────────────────────────────────
    radii = _crack_tip_distance(coords, tip_xy)

    r_train = cfg.data.r_train_min      # 10.0 mm
    r_test_lo = cfg.data.r_test_min     # 0.5 mm
    r_test_hi = cfg.data.r_test_max     # 10.0 mm

    train_mask = radii > r_train                            # far-field
    test_mask = (radii > r_test_lo) & (radii <= r_test_hi)  # near-tip
    excl_mask = radii <= r_test_lo                           # singular core

    n_train = train_mask.sum()
    n_test  = test_mask.sum()
    n_total = len(coords)
    print(f"[data_strain] Total: {n_total}  |  "
          f"Train (r>{r_train}mm): {n_train}  |  "
          f"Test ({r_test_lo}<r≤{r_test_hi}mm): {n_test}  |  "
          f"Excluded (r≤{r_test_lo}mm): {excl_mask.sum()}")

    if n_test == 0:
        print("[WARNING] No nodes in test region! Check crack-tip detection.")

    # ── Fit scalers on FULL dataset ──────────────────────────────────────
    x_scaler = StandardScaler().fit(coords)
    strain_scaler = StandardScaler().fit(strains)

    X_all_sc = x_scaler.transform(coords).astype(np.float32)
    S_all_sc = strain_scaler.transform(strains).astype(np.float32)

    # ── Sparse subsample from far-field ONLY ─────────────────────────────
    rng = np.random.RandomState(cfg.data.random_seed)
    train_idx = np.where(train_mask)[0]
    n_sparse = max(1, int(len(train_idx) * cfg.data.fraction))
    chosen = rng.choice(train_idx, n_sparse, replace=False)

    print(f"[data_strain] Sparse training points: {n_sparse} "
          f"({cfg.data.fraction*100:.0f}% of far-field)")

    dev = cfg.device
    return {
        # Training (far-field, sparse)
        "X_train":       torch.tensor(X_all_sc[chosen], dtype=torch.float32, device=dev),
        "strain_train":  torch.tensor(S_all_sc[chosen], dtype=torch.float32, device=dev),
        # Test (near-tip, ALL nodes in test region)
        "X_test":        torch.tensor(X_all_sc[test_mask], dtype=torch.float32, device=dev),
        "strain_test":   torch.tensor(S_all_sc[test_mask], dtype=torch.float32, device=dev),
        # Full domain
        "X_full":        torch.tensor(X_all_sc, dtype=torch.float32, device=dev),
        "strain_full":   torch.tensor(S_all_sc, dtype=torch.float32, device=dev),
        # Scalers
        "x_scaler":      x_scaler,
        "strain_scaler": strain_scaler,
        # Raw (for plotting)
        "strains_raw":   strains,
        "coords_raw":    coords,
        "radii":         radii,
        "train_mask":    train_mask,
        "test_mask":     test_mask,
        "vm_raw":        vm_raw,
        # Detected crack tip (single source of truth)
        "crack_tip":     tip_info,
        "tip_xy":        tip_xy,
    }
