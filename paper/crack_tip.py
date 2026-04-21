"""
Gradient-based crack-tip detection from FEM data.

The crack tip is the interior node with the maximum local gradient of
von Mises stress, computed via k-nearest neighbor finite differences.
Boundary nodes are excluded to avoid false positives from applied loads.

This module is the SINGLE SOURCE OF TRUTH for crack-tip coordinates.
No hardcoded crack-tip values may be used elsewhere.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from typing import Dict, Tuple


def detect_crack_tip_from_gradient(
    df: pd.DataFrame,
    stress_col: str = "S-Mises",
    k_neighbors: int = 20,
    boundary_tol: float = 1e-6,
) -> Dict:
    """
    Detect crack tip using maximum interior stress gradient.

    The crack tip is identified as the interior node where the local
    von Mises stress gradient is steepest — this corresponds to the
    1/√r singularity in LEFM.

    Boundary nodes (X, Y, or Z at domain min/max) are excluded to
    avoid false positives from applied loads or boundary conditions.

    Parameters
    ----------
    df : pd.DataFrame
        FEM data with columns: Node Label, X, Y, Z, <stress_col>
    stress_col : str
        Name of the stress column (after .str.strip() on headers).
    k_neighbors : int
        Number of nearest neighbors for gradient estimation.
    boundary_tol : float
        Tolerance for identifying boundary nodes.

    Returns
    -------
    dict with keys:
        node_label : int
        x, y, z    : float  (crack-tip coordinates)
        stress     : float  (von Mises stress at tip)
        gradient   : float  (stress gradient magnitude)
    """
    # Clean columns
    df = df.copy()
    df.columns = df.columns.str.strip()

    # Validate required columns
    for c in ["X", "Y", "Z", stress_col]:
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found. Available: {list(df.columns)}")

    # Drop NaN / inf
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=[stress_col, "X", "Y", "Z"]).reset_index(drop=True)

    coords = df[["X", "Y", "Z"]].values.astype(np.float64)
    stress = df[stress_col].values.astype(np.float64)

    # ── 1. Exclude boundary nodes ────────────────────────────────────────
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)

    interior_mask = np.all(
        (coords > mins + boundary_tol) &
        (coords < maxs - boundary_tol),
        axis=1,
    )

    if interior_mask.sum() < k_neighbors:
        raise RuntimeError(
            f"Only {interior_mask.sum()} interior nodes found — not enough."
        )

    coords_i = coords[interior_mask]
    stress_i = stress[interior_mask]
    idx_map = np.where(interior_mask)[0]  # map back to full df

    # ── 2. Compute local stress gradient via k-NN ────────────────────────
    tree = cKDTree(coords_i)
    grad_mag = np.zeros(len(coords_i))

    for i in range(len(coords_i)):
        _, nn_idx = tree.query(coords_i[i], k=k_neighbors)
        dists = np.linalg.norm(coords_i[nn_idx] - coords_i[i], axis=1)
        d_stress = np.abs(stress_i[nn_idx] - stress_i[i])
        grad_mag[i] = np.mean(d_stress / (dists + 1e-12))

    # ── 3. Crack tip = max gradient ──────────────────────────────────────
    best = np.argmax(grad_mag)
    best_full = idx_map[best]
    row = df.iloc[best_full]

    node_label = int(row.get("Node Label", -1))
    result = {
        "node_label": node_label,
        "x": float(row["X"]),
        "y": float(row["Y"]),
        "z": float(row["Z"]),
        "stress": float(row[stress_col]),
        "gradient": float(grad_mag[best]),
    }

    return result


def print_crack_tip(tip: Dict) -> None:
    """Print crack-tip identification summary."""
    print("\n" + "=" * 50)
    print("  [Crack-tip identification — gradient-based]")
    print("=" * 50)
    print(f"  Node Label:       {tip['node_label']}")
    print(f"  X:                {tip['x']:.4f} mm")
    print(f"  Y:                {tip['y']:.4f} mm")
    print(f"  Z:                {tip['z']:.4f} mm")
    print(f"  Von Mises Stress: {tip['stress']:.4f} MPa")
    print(f"  Stress Gradient:  {tip['gradient']:.4f}")
    print("=" * 50 + "\n")


def crack_tip_xy(tip: Dict) -> Tuple[float, float]:
    """Extract (x, y) tuple from crack-tip result dict."""
    return (tip["x"], tip["y"])
