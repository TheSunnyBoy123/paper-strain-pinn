"""
Comparison for the spatial-split strain experiment.

Both models trained on far-field ONLY (r > 10 mm).
Evaluation focuses on near-tip region (0.5 < r ≤ 10 mm) where the PINN
must extrapolate using its Williams enrichment while the baseline NN has
no structural guidance.

Figures
-------
  Fig 1 — Near-tip stress contours: FEM vs PINN vs NN (test region only)
  Fig 2 — Near-tip absolute error maps
  Fig 3 — Radial decay: σ_yy(r) on log-log  (KEY RESULT)
  Fig 4 — Train vs test generalisation

Tables
------
  metrics_test_region.csv   — MSE, MAE, R² in test region
  K_I_comparison.csv        — stress intensity factor recovery
"""

import csv
import math
import os
import sys
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.interpolate import griddata
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import PINNConfig
from physics import compute_strains, compute_stresses, compute_von_mises

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ══════════════════════════════════════════════════════════════════════════
# Stress / strain extraction
# ══════════════════════════════════════════════════════════════════════════
def _pinn_eval(model, x_scaled, E, nu, plane="stress"):
    """PINN: displacements → autodiff → strains → stress."""
    model.eval()
    x = x_scaled.clone().detach().requires_grad_(True)
    with torch.enable_grad():
        u, v = model(x)
        exx, eyy, exy = compute_strains(u, v, x, model.x_std)
        sxx, syy, sxy = compute_stresses(exx, eyy, exy, E, nu, plane)
        vm = compute_von_mises(sxx, syy, sxy)
    return {k: v.detach().cpu().numpy().ravel() for k, v in {
        "eps_xx": exx, "eps_yy": eyy, "eps_xy": exy,
        "sig_xx": sxx, "sig_yy": syy, "sig_xy": sxy, "vm": vm,
    }.items()}


def _nn_eval(model, x_scaled, strain_scaler, E, nu, plane="stress"):
    """Baseline NN: direct strain → post-hoc Hooke's law (NOT physics-consistent)."""
    model.eval()
    with torch.no_grad():
        pred_sc = model(x_scaled).cpu().numpy()
    pred = strain_scaler.inverse_transform(pred_sc)
    exx, eyy = pred[:, 0], pred[:, 1]
    exy = np.zeros_like(exx)

    C = E / (1.0 - nu**2) if plane == "stress" else E / ((1+nu)*(1-2*nu))
    if plane == "stress":
        sxx = C * (exx + nu * eyy)
        syy = C * (eyy + nu * exx)
    else:
        sxx = C * ((1-nu)*exx + nu*eyy)
        syy = C * (nu*exx + (1-nu)*eyy)
    sxy = np.zeros_like(sxx)
    vm = np.sqrt(sxx**2 - sxx*syy + syy**2 + 3*sxy**2 + 1e-8)
    return {"eps_xx": exx, "eps_yy": eyy, "eps_xy": exy,
            "sig_xx": sxx, "sig_yy": syy, "sig_xy": sxy, "vm": vm}


def _fem_stress(strains_raw, E, nu, plane="stress"):
    """Derive stresses from FEM strains via Hooke's law (reference)."""
    exx, eyy = strains_raw[:, 0], strains_raw[:, 1]
    C = E / (1.0 - nu**2) if plane == "stress" else E / ((1+nu)*(1-2*nu))
    if plane == "stress":
        sxx = C * (exx + nu * eyy)
        syy = C * (eyy + nu * exx)
    else:
        sxx = C * ((1-nu)*exx + nu*eyy)
        syy = C * (nu*exx + (1-nu)*eyy)
    vm = np.sqrt(sxx**2 - sxx*syy + syy**2 + 1e-8)
    return {"sig_xx": sxx, "sig_yy": syy, "vm": vm}


# ══════════════════════════════════════════════════════════════════════════
# Grid / polar helpers
# ══════════════════════════════════════════════════════════════════════════
def _grid(x, y, v, res=250):
    xi = np.linspace(x.min(), x.max(), res)
    yi = np.linspace(y.min(), y.max(), res)
    gx, gy = np.meshgrid(xi, yi)
    gz = griddata(np.column_stack([x, y]), v, (gx, gy), method="linear")
    return gx, gy, gz


def _polar(x, y, tip):
    return np.sqrt((x - tip[0])**2 + (y - tip[1])**2), \
           np.arctan2(y - tip[1], x - tip[0])


# ══════════════════════════════════════════════════════════════════════════
# Main comparison driver
# ══════════════════════════════════════════════════════════════════════════
def compare_strain(
    pinn_model, baseline_model, cfg: PINNConfig, data: Dict,
    pinn_history=None, baseline_history=None,
    save_dir="paper/results_strain",
):
    mat = cfg.material
    tip = np.array(data["tip_xy"])  # from gradient-based detection
    os.makedirs(save_dir, exist_ok=True)

    coords   = data["coords_raw"]
    strains  = data["strains_raw"]
    radii    = data["radii"]
    train_m  = data["train_mask"]
    test_m   = data["test_mask"]
    x_pts, y_pts = coords[:, 0], coords[:, 1]

    # Evaluate full domain
    X_full = data["X_full"]
    pinn = _pinn_eval(pinn_model, X_full, mat.E, mat.nu, mat.plane)
    nn   = _nn_eval(baseline_model, X_full, data["strain_scaler"],
                    mat.E, mat.nu, mat.plane)
    fem_s = _fem_stress(strains, mat.E, mat.nu, mat.plane)

    K_I = pinn_model.K_I.item()
    print(f"\n[compare] Learned K_I = {K_I:.4f} MPa·√mm")

    # ── Tables ───────────────────────────────────────────────────────────
    _table_test_metrics(strains, pinn, nn, fem_s, test_m, save_dir)
    _table_train_metrics(strains, pinn, nn, fem_s, train_m, save_dir)
    _table_KI(K_I, save_dir)

    # ── Figures ──────────────────────────────────────────────────────────
    plot_neartip_contours(x_pts, y_pts, fem_s, pinn, nn, test_m, tip, save_dir)
    plot_neartip_error(x_pts, y_pts, strains, pinn, nn, test_m, tip, save_dir)
    plot_radial_decay(pinn, nn, fem_s, radii, x_pts, y_pts, tip, K_I, save_dir)
    plot_generalisation(strains, pinn, nn, fem_s, radii, train_m, test_m, save_dir)

    if pinn_history and baseline_history:
        plot_training(pinn_history, baseline_history, save_dir)

    print(f"\n[compare] All outputs → {save_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TABLE — Test-region metrics (near-tip, 0.5 < r ≤ 10 mm)
# ══════════════════════════════════════════════════════════════════════════
def _table_test_metrics(strains, pinn, nn, fem_s, test_m, save_dir):
    print("\n" + "=" * 70)
    print("  TEST REGION (near-tip, unseen during training)")
    print("=" * 70)
    print(f"  {'Metric':<10} {'Model':<15} {'MSE':>14} {'MAE':>14} {'R²':>12}")
    print("  " + "-" * 65)

    rows = []
    for label, fem_v, key in [
        ("ε_xx",  strains[test_m, 0], "eps_xx"),
        ("ε_yy",  strains[test_m, 1], "eps_yy"),
        ("σ_yy",  fem_s["sig_yy"][test_m], "sig_yy"),
        ("σ_vm",  fem_s["vm"][test_m], "vm"),
    ]:
        for name, d in [("PINN", pinn), ("Baseline NN", nn)]:
            pred = np.nan_to_num(d[key][test_m])
            ref  = np.nan_to_num(fem_v)
            mse = mean_squared_error(ref, pred)
            mae = mean_absolute_error(ref, pred)
            r2  = r2_score(ref, pred)
            print(f"  {label:<10} {name:<15} {mse:>14.2e} {mae:>14.2e} {r2:>12.6f}")
            rows.append([label, name, f"{mse:.2e}", f"{mae:.2e}", f"{r2:.6f}"])

    path = os.path.join(save_dir, "metrics_test_region.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Component", "Model", "MSE", "MAE", "R²"])
        w.writerows(rows)
    print(f"\n  → {path}")


# ══════════════════════════════════════════════════════════════════════════
# TABLE — Train-region metrics (sanity check)
# ══════════════════════════════════════════════════════════════════════════
def _table_train_metrics(strains, pinn, nn, fem_s, train_m, save_dir):
    print("\n  TRAIN REGION (far-field, seen during training):")
    rows = []
    for label, fem_v, key in [
        ("ε_xx",  strains[train_m, 0], "eps_xx"),
        ("ε_yy",  strains[train_m, 1], "eps_yy"),
        ("σ_vm",  fem_s["vm"][train_m], "vm"),
    ]:
        for name, d in [("PINN", pinn), ("Baseline NN", nn)]:
            pred = np.nan_to_num(d[key][train_m])
            ref  = np.nan_to_num(fem_v)
            mse = mean_squared_error(ref, pred)
            r2  = r2_score(ref, pred)
            print(f"    {label:<10} {name:<15} MSE {mse:.2e}  R² {r2:.6f}")
            rows.append([label, name, f"{mse:.2e}", f"{r2:.6f}"])

    path = os.path.join(save_dir, "metrics_train_region.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Component", "Model", "MSE", "R²"])
        w.writerows(rows)
    print(f"  → {path}")


# ══════════════════════════════════════════════════════════════════════════
# TABLE — K_I Recovery
# ══════════════════════════════════════════════════════════════════════════
def _table_KI(K_I, save_dir):
    path = os.path.join(save_dir, "K_I_comparison.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "K_I (MPa√mm)", "Notes"])
        w.writerow(["Enriched PINN", f"{K_I:.4f}", "Learned (physics-informed)"])
        w.writerow(["Baseline NN", "N/A", "No displacement pathway"])
    print(f"\n  K_I = {K_I:.4f} MPa·√mm  → {path}")

    # LaTeX
    print("\n  LaTeX:")
    print("  \\begin{tabular}{lrl}")
    print("  \\toprule")
    print("  Method & $K_I$ (MPa$\\sqrt{\\text{mm}}$) & Notes \\\\")
    print("  \\midrule")
    print(f"  Enriched PINN & {K_I:.4f} & Learned via physics-informed training \\\\")
    print("  Baseline NN & N/A & Cannot infer $K_I$ \\\\")
    print("  \\bottomrule")
    print("  \\end{tabular}")


# ══════════════════════════════════════════════════════════════════════════
# FIG 1 — Near-tip stress contours (test region)
# ══════════════════════════════════════════════════════════════════════════
def plot_neartip_contours(x, y, fem_s, pinn, nn, test_m, tip, save_dir):
    """Von Mises stress in the test region: FEM vs PINN vs NN."""
    xt, yt = x[test_m], y[test_m]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    data_list = [
        (fem_s["vm"][test_m], "(a) FEM Ground Truth"),
        (pinn["vm"][test_m],  "(b) Enriched PINN"),
        (nn["vm"][test_m],    "(c) Baseline NN"),
    ]

    vmin = min(d[0].min() for d in data_list)
    vmax = max(d[0].max() for d in data_list)

    for ax, (vals, title) in zip(axes, data_list):
        sc = ax.scatter(xt, yt, c=vals, cmap="inferno", s=8,
                        vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("$x$ [mm]")
        ax.set_ylabel("$y$ [mm]")
        ax.set_aspect("equal")
        ax.plot(*tip, "w+", ms=12, mew=2)  # crack tip marker

    cbar = fig.colorbar(sc, ax=axes.tolist(), fraction=0.02, pad=0.03)
    cbar.set_label("$\\sigma_{\\mathrm{vm}}$ [MPa]")
    fig.suptitle("Near-Tip Stress — Test Region (unseen during training)",
                 fontsize=13, y=1.02)
    plt.tight_layout()
    out = os.path.join(save_dir, "fig_neartip_contours.png")
    plt.savefig(out)
    plt.close()
    print(f"  Fig 1 → {out}")


# ══════════════════════════════════════════════════════════════════════════
# FIG 2 — Near-tip error maps
# ══════════════════════════════════════════════════════════════════════════
def plot_neartip_error(x, y, strains, pinn, nn, test_m, tip, save_dir):
    """Absolute strain error in the test region."""
    xt, yt = x[test_m], y[test_m]

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    for row, (comp, key, label) in enumerate([
        ("ε_xx", "eps_xx", "$|\\Delta \\varepsilon_{xx}|$"),
        ("ε_yy", "eps_yy", "$|\\Delta \\varepsilon_{yy}|$"),
    ]):
        fem_v = strains[test_m, row]
        err_p = np.abs(pinn[key][test_m] - fem_v)
        err_n = np.abs(nn[key][test_m] - fem_v)
        vmax = max(err_p.max(), err_n.max())

        for col, (err, mname) in enumerate([
            (err_p, "PINN"), (err_n, "Baseline NN"),
        ]):
            ax = axes[row, col]
            sc = ax.scatter(xt, yt, c=err, cmap="hot_r", s=8,
                            vmin=0, vmax=vmax)
            ax.set_title(f"{mname} {label}")
            ax.set_xlabel("$x$ [mm]")
            ax.set_ylabel("$y$ [mm]")
            ax.set_aspect("equal")
            ax.plot(*tip, "k+", ms=12, mew=2)

        fig.colorbar(sc, ax=axes[row, :].tolist(), fraction=0.02, pad=0.03,
                     label=label)

    fig.suptitle("Strain Error — Test Region (unseen during training)",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    out = os.path.join(save_dir, "fig_neartip_error.png")
    plt.savefig(out)
    plt.close()
    print(f"  Fig 2 → {out}")


# ══════════════════════════════════════════════════════════════════════════
# FIG 3 — Radial decay  σ_yy(r)  (KEY PHYSICS RESULT)
# ══════════════════════════════════════════════════════════════════════════
def plot_radial_decay(pinn, nn, fem_s, radii, x_pts, y_pts, tip, K_I, save_dir):
    """Log-log plot of |σ_yy| vs r along θ ≈ 0, with LEFM 1/√r reference.

    Points along θ ≈ 0 (ahead of crack tip) show the singular stress field.
    The PINN should follow 1/√r; the baseline NN should deviate.

    Only uses nodes with |θ| < 10° and 0.5 < r < 10 mm.
    Requires ≥ 30 valid points, otherwise prints warning and skips.
    """
    _, theta = _polar(x_pts, y_pts, tip)

    # Angular window: |θ| < 10°, radial: near-tip test region
    max_deg = 10
    ang_m = np.abs(theta) < np.deg2rad(max_deg)
    rad_m = (radii > 0.5) & (radii < 10.0)
    mask = ang_m & rad_m

    n = mask.sum()
    print(f"\n  Radial decay: {n} points, |θ| < {max_deg}°, 0.5 < r < 10 mm")
    if n < 30:
        print(f"    WARNING: only {n} valid points (need ≥ 30) — skipping plot")
        return

    r_m = radii[mask]
    order = np.argsort(r_m)
    r_s = r_m[order]

    syy_fem  = np.abs(fem_s["sig_yy"][mask][order])
    syy_pinn = np.abs(pinn["sig_yy"][mask][order])
    syy_nn   = np.abs(nn["sig_yy"][mask][order])

    # LEFM reference: σ_yy(r, θ=0) = K_I / √(2πr)
    r_ref = np.logspace(np.log10(0.5), np.log10(50), 200)
    syy_lefm = np.abs(K_I) / np.sqrt(2.0 * np.pi * r_ref)

    fig, ax = plt.subplots(figsize=(9, 6.5))

    ax.loglog(r_s, syy_fem,  "kx", ms=6, alpha=0.5, zorder=2,
              label="FEM  $|\\sigma_{yy}|$")
    ax.loglog(r_s, syy_pinn, "ro", ms=5, alpha=0.7, zorder=3,
              label="Enriched PINN")
    ax.loglog(r_s, syy_nn,   "bs", ms=4, alpha=0.5, zorder=2,
              label="Baseline NN (post-hoc)")
    ax.loglog(r_ref, syy_lefm, "k--", lw=2, alpha=0.8, zorder=4,
              label=f"LEFM:  $K_I/\\sqrt{{2\\pi r}}$  ($K_I={K_I:.1f}$)")

    # Mark train/test boundary
    ax.axvline(10.0, color="gray", ls=":", lw=1.5, alpha=0.6,
               label="Train/test boundary ($r=10$ mm)")
    ax.axvline(0.5, color="gray", ls="-.", lw=1, alpha=0.4,
               label="Excluded ($r=0.5$ mm)")

    ax.set_xlabel("Distance from crack tip  $r$ [mm]")
    ax.set_ylabel("$|\\sigma_{yy}|$ [MPa]")
    ax.set_title(f"Radial Stress Decay  ($|\\theta| < {max_deg}°$, Mode I)")
    ax.legend(framealpha=0.9, fontsize=9)
    ax.grid(True, which="both", alpha=0.2)

    # Caption annotation
    ax.text(0.97, 0.03,
            "Training data: $r > 10$ mm only.\n"
            "PINN extrapolates via Williams enrichment;\n"
            "NN has no physics to guide extrapolation.",
            transform=ax.transAxes, fontsize=8,
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.4", fc="lightyellow",
                      ec="gray", alpha=0.85))

    plt.tight_layout()
    out = os.path.join(save_dir, "fig_radial_decay.png")
    plt.savefig(out)
    plt.close()
    print(f"  Fig 3 → {out}")


# ══════════════════════════════════════════════════════════════════════════
# FIG 4 — Generalisation: train vs test error
# ══════════════════════════════════════════════════════════════════════════
def plot_generalisation(strains, pinn, nn, fem_s, radii, train_m, test_m, save_dir):
    """Bar chart comparing train-region and test-region errors.

    Expect: NN has low train error but high test error (no extrapolation).
    PINN has moderate train error but much lower test error near tip.
    """
    results = {}
    for region, mask, label in [
        ("Train\n($r > 10$ mm)", train_m, "train"),
        ("Test\n($0.5 < r ≤ 10$ mm)", test_m, "test"),
    ]:
        for model, d, mname in [
            ("PINN", pinn, "pinn"),
            ("NN", nn, "nn"),
        ]:
            for comp, fem_v, key in [
                ("ε_xx",  strains[mask, 0], "eps_xx"),
                ("ε_yy",  strains[mask, 1], "eps_yy"),
                ("σ_vm",  fem_s["vm"][mask], "vm"),
            ]:
                pred = np.nan_to_num(d[key][mask])
                ref  = np.nan_to_num(fem_v)
                mae = mean_absolute_error(ref, pred)
                results[(label, mname, comp)] = mae

    # Plot grouped bars: train vs test for each model/component
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    comps = ["ε_xx", "ε_yy", "σ_vm"]
    colors_pinn = ["#d62728", "#ff7f0e"]   # train, test
    colors_nn   = ["#1f77b4", "#2ca02c"]

    for ax, comp in zip(axes, comps):
        train_pinn = results[("train", "pinn", comp)]
        test_pinn  = results[("test",  "pinn", comp)]
        train_nn   = results[("train", "nn",   comp)]
        test_nn    = results[("test",  "nn",   comp)]

        x = np.array([0, 1])
        w = 0.35
        bars1 = ax.bar(x - w/2, [train_pinn, test_pinn], w,
                       label="PINN", color=["#d62728", "#d62728"],
                       alpha=[0.5, 1.0])
        bars2 = ax.bar(x + w/2, [train_nn, test_nn], w,
                       label="Baseline NN", color=["#1f77b4", "#1f77b4"],
                       alpha=[0.5, 1.0])

        # Adjust alpha
        bars1[0].set_alpha(0.5)
        bars1[1].set_alpha(1.0)
        bars2[0].set_alpha(0.5)
        bars2[1].set_alpha(1.0)

        ax.set_xticks(x)
        ax.set_xticklabels(["Train\n($r>10$mm)", "Test\n($0.5<r≤10$mm)"])
        ax.set_ylabel("MAE")
        ax.set_title(f"{comp}")
        ax.legend()

    fig.suptitle("Generalisation: Far-Field Training → Near-Tip Testing",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    out = os.path.join(save_dir, "fig_generalisation.png")
    plt.savefig(out)
    plt.close()
    print(f"  Fig 4 → {out}")


# ══════════════════════════════════════════════════════════════════════════
# FIG — Training convergence
# ══════════════════════════════════════════════════════════════════════════
def plot_training(pinn_hist, nn_hist, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.semilogy(pinn_hist["loss_total"], label="Total", lw=1.5, color="k")
    ax.semilogy(pinn_hist["L_PDE"],     label="$L_{\\mathrm{PDE}}$",
                lw=1, alpha=0.7, color="tab:blue")
    ax.semilogy(pinn_hist["L_strain"],  label="$L_{\\mathrm{strain}}$",
                lw=1, alpha=0.7, color="tab:red")
    if "L_N" in pinn_hist:
        ax.semilogy(pinn_hist["L_N"], label="$L_N$",
                    lw=0.8, alpha=0.5, color="tab:green")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.set_title("(a) PINN Training Losses")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.2)

    ax = axes[1]
    ax.semilogy(pinn_hist["L_strain"],
                label="PINN ($L_{\\mathrm{strain}}$)", lw=1.5, color="tab:red")
    ax.semilogy(nn_hist["loss"],
                label="Baseline NN", lw=1.5, color="tab:blue")
    ax.set_xlabel("Epoch / Iteration")
    ax.set_ylabel("Strain MSE (scaled)")
    ax.set_title("(b) Strain Loss: PINN vs Baseline NN")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    out = os.path.join(save_dir, "fig_training.png")
    plt.savefig(out)
    plt.close()
    print(f"  Fig (training) → {out}")


# ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Use 'python paper/run_strain.py --compare'")
