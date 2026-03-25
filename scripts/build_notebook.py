"""Generate `notebook/american-options-pricing-comparison.ipynb` from embedded cell sources. Run from the repository root."""
import json
import uuid
from pathlib import Path


def _cell_id() -> str:
    return uuid.uuid4().hex[:12]


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {"id": _cell_id()},
        "source": [line + "\n" for line in text.split("\n")],
    }


def code(text: str) -> dict:
    lines = text.split("\n")
    src = [ln + "\n" for ln in lines[:-1]]
    if lines:
        src.append(lines[-1] + ("\n" if not lines[-1].endswith("\n") else ""))
    return {
        "cell_type": "code",
        "metadata": {"id": _cell_id()},
        "outputs": [],
        "execution_count": None,
        "source": src,
    }


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebook" / "american-options-pricing-comparison.ipynb"

cells: list[dict] = []

cells.append(
    md(
        r"""# American Option Pricing: Finite Difference vs. Least-Squares Monte Carlo

**American put under GBM:** compare **implicit FD** (backward PDE on a spot / time-to-maturity grid) and **Longstaff–Schwartz LSM** (paths + backward regression)—prices at $S_0$, early-exercise boundary **proxies**, and sample paths with LSM exercise markers. Numerics live in `src/american_options.py`; this notebook is the walkthrough."""
    )
)

cells.append(
    md(
        r"""## 1. Overview

**Goal.** Price the same American put with two standard numerical methods and compare prices and implied exercise boundaries.

**Finite differences.** Discretize the backward Black–Scholes PDE in spot $S$ and time-to-maturity $\tau$ and enforce the American constraint $V \ge (K-S)^+$ after each implicit time step.

**LSM.** Simulate risk-neutral paths, then work backward in time: at each exercise date, regress discounted future cashflows on basis functions of spot to estimate continuation value, and exercise when intrinsic value dominates.

**Why American vs. European.** American puts admit optimal early exercise when sufficiently in-the-money. The free boundary $S^*(\tau)$ is unknown and coupled to the option value, so pricing requires either a PDE with a variational/constraint formulation, simulation with backward dynamic programming (LSM), or other numerical methods.

**This notebook.** We report FD and LSM prices at $S_0$, absolute and relative differences, overlay approximate boundaries $S^*(\tau)$, and show a small sample of paths with LSM exercise times.""",
    )
)

cells.append(
    md(
        r"""## 2. Methods

**Setup.** Under the risk-neutral measure, $dS_t = r S_t\, dt + \sigma S_t\, dW_t$. The American put has payoff $(K - S)^+$ and maturity $T$.

**FD (implicit Euler).** On a uniform grid in $S$ and $\tau$, we use implicit Euler for the spatial operator and tridiagonal solves each step. At $S=0$ the American put is worth $K$; at $S = S_{\max}$ we use the European far-boundary approximation. After each solve we set $V = \max(V,\, \text{intrinsic})$ for the American surface.

**Early exercise boundary (FD).** We approximate $S^*(\tau)$ as the largest in-the-money grid point where the FD American value is within a small tolerance of intrinsic (excluding the trivial OTM region where both are near zero).

**LSM.** Paths are generated with exact transition over equal $\Delta t$. Backward induction: only in-the-money paths that are still alive enter the least-squares regression of continuation value on a low-order polynomial in $S$. Exercise if intrinsic $\ge$ fitted continuation.

**Boundary (LSM).** Exercise locations are noisy; we summarize exercised spots at each time with a high empirical quantile (here ~80th percentile) and apply a short rolling median for a smoother curve to compare visually with the FD boundary.""",
    )
)

cells.append(
    md(
        """## 3. Imports and setup

The implementation is in `src/american_options.py` (imported below) so the same code can be tested and reused. Run Jupyter from the **repository root** (or from `notebook/`; the snippet searches both).

**Reproducibility:** `RNG_SEED` fixes path simulation and any random subsampling; figures are written to `figures/` relative to the repo root.""",
    )
)

cells.append(
    code(
        r"""import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Repo root: cwd or parent of cwd when launched from notebook/
_here = Path.cwd().resolve()
REPO_ROOT = None
for candidate in (_here, _here.parent):
    if (candidate / "src" / "american_options.py").is_file():
        sys.path.insert(0, str(candidate / "src"))
        REPO_ROOT = candidate
        break
if REPO_ROOT is None:
    raise FileNotFoundError("Could not find src/american_options.py; open Jupyter from the repo root.")

from american_options import (
    american_put_finite_difference,
    extract_fd_exercise_boundary,
    lsm_american_put,
    lsm_implied_exercise_boundary,
    mask_path_after_exercise,
    rolling_median,
    simulate_gbm_paths,
)

np.set_printoptions(precision=6, suppress=True)

RNG_SEED = 12_345
rng = np.random.default_rng(RNG_SEED)

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    try:
        plt.style.use("seaborn-whitegrid")
    except OSError:
        pass
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)""",
    )
)

cells.append(
    md(
        r"""## 4. Module map (`src/american_options.py`)

| Component | Role |
|-----------|------|
| `payoff_put` | Intrinsic $(K-S)^+$ |
| `solve_tridiag` | Thomas algorithm for implicit FD step |
| `american_put_finite_difference` | European + American surfaces on $(\tau, S)$ grid |
| `extract_fd_exercise_boundary` | Boundary from FD surface |
| `simulate_gbm_paths` | Risk-neutral GBM paths (vectorized) |
| `poly_basis` | Polynomial basis for LSM regression |
| `lsm_american_put` | LSM price, exercise indices, regression coefficients |
| `lsm_implied_exercise_boundary` | Quantile-based boundary from exercise decisions |
| `mask_path_after_exercise` | NaN mask after first exercise for plotting |
| `rolling_median` | Smoothing without extra dependencies |

See docstrings in `src/american_options.py` for details.""",
    )
)

cells.append(
    md(
        """## 5. Experiment configuration

Parameters illustrate a **long-dated, in-the-money put** ($S_0 < K$) where early exercise is relevant. The FD grid uses moderate $M$ and $N$ for a stable implicit scheme; LSM uses many paths to reduce Monte Carlo noise. Varying `M`, `N`, `N_PATHS`, `N_STEPS`, basis degree, or boundary quantile trades accuracy against runtime and smoothness.""",
    )
)

cells.append(
    code(
        """# Contract and model
S0 = 100.0
K = 110.0
R = 0.03
SIGMA = 0.10
T = 10.0

# Finite-difference grid
SMAX_MULT = 1.5
M_SPOT = 600
N_TAU = 1200

# Monte Carlo
N_PATHS = 200_000
N_STEPS = 200

LSM_BASIS_DEGREE = 2
LSM_BOUNDARY_QUANTILE = 0.80
MIN_EXERCISES_PER_STEP = 50

DT = T / N_STEPS

print("Contract:", f"S0={S0}, K={K}, r={R}, sigma={SIGMA}, T={T}")
print("FD grid:", f"M={M_SPOT}, N={N_TAU}, S_max={SMAX_MULT}*K")
print("LSM:", f"paths={N_PATHS}, steps={N_STEPS}, basis degree={LSM_BASIS_DEGREE}")""",
    )
)

cells.append(md("""## 6. Results"""))

cells.append(
    md(
        """### 6.1 Finite-difference price and boundary

The FD American value at $S_0$ is obtained by linear interpolation on the terminal-time slice ($\\tau = T$). The boundary curve is a discrete diagnostic and depends on the tolerance used to classify `continuation ≈ intrinsic`.""",
    )
)

cells.append(
    code(
        """tau_fd, S_grid, _V_eur, V_am, intrinsic = american_put_finite_difference(
    K=K,
    r=R,
    sigma=SIGMA,
    T=T,
    Smax_mult=SMAX_MULT,
    M=M_SPOT,
    N=N_TAU,
)

price_fd = float(np.interp(S0, S_grid, V_am[-1, :]))
tau_b_fd, Sstar_fd = extract_fd_exercise_boundary(
    tau_fd, S_grid, V_am, intrinsic, tol=1e-3
)

print(f"FD American put at S0={S0}: {price_fd:.6f}")
print(
    "FD boundary S*(tau) range (finite grid): "
    f"min={np.nanmin(Sstar_fd):.4f}, max={np.nanmax(Sstar_fd):.4f}"
)""",
    )
)

cells.append(
    md(
        """### 6.2 Least-squares Monte Carlo price

Path simulation uses `numpy.random.Generator` with the fixed seed `RNG_SEED`. The LSM estimator is biased low for finite paths (sub-optimal exercise from estimated continuation); variance scales roughly with $1/\\sqrt{M}$ for the price.""",
    )
)

cells.append(
    code(
        """S_paths = simulate_gbm_paths(S0, R, SIGMA, T, N_STEPS, N_PATHS, rng)

price_lsm, ex_idx, stop, _coefs = lsm_american_put(
    S_paths, K, R, DT, basis_degree=LSM_BASIS_DEGREE
)

print(f"LSM American put at S0={S0}: {price_lsm:.6f}")""",
    )
)

cells.append(
    md(
        """### 6.3 Price comparison

For this parameter set, FD and LSM should agree within a small band set by discretization, regression error, and Monte Carlo noise—not exact equality.""",
    )
)

cells.append(
    code(
        """abs_diff = abs(price_fd - price_lsm)
rel_diff = abs_diff / abs(price_fd) if price_fd != 0 else np.nan

print("Price comparison")
print(f"  FD  : {price_fd:.6f}")
print(f"  LSM : {price_lsm:.6f}")
print(f"  |Δ| : {abs_diff:.6f}")
print(f"  |Δ|/|FD|: {rel_diff:.4%}")""",
    )
)

cells.append(
    md(
        """### 6.4 Early exercise boundary comparison

FD boundary is a direct read from the PDE surface. The LSM boundary is a **proxy**: exercise decisions are pathwise noisy, so we use a quantile of exercised spots per time step and light smoothing. Shape agreement is more informative than pointwise overlap.""",
    )
)

cells.append(
    code(
        r"""tau_lsm, Sstar_lsm_raw = lsm_implied_exercise_boundary(
    S_paths,
    stop,
    DT,
    T,
    quantile=LSM_BOUNDARY_QUANTILE,
    min_exercises=MIN_EXERCISES_PER_STEP,
)

if len(Sstar_lsm_raw) > 0:
    Sstar_lsm_plot = rolling_median(Sstar_lsm_raw, window=5)
    tau_lsm_plot = tau_lsm
else:
    Sstar_lsm_plot = Sstar_lsm_raw
    tau_lsm_plot = tau_lsm

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(tau_b_fd, Sstar_fd, label=r"FD boundary $S^*_{\mathrm{FD}}(\tau)$", color="C0")
if len(Sstar_lsm_plot) > 0:
    ax.plot(
        tau_lsm_plot,
        Sstar_lsm_plot,
        "--",
        label=r"LSM implied boundary $S^*_{\mathrm{LSM}}(\tau)$ (smoothed)",
        color="C1",
    )
ax.set_xlabel(r"Time to maturity $\tau$ (years)")
ax.set_ylabel(r"Exercise boundary $S^*(\tau)$")
ax.set_title("American put: early exercise boundary (FD vs LSM)")
ax.invert_xaxis()
ax.legend(loc="best")
fig.tight_layout()
fig.savefig(FIG_DIR / "boundary_fd_vs_lsm.png", dpi=150)
plt.show()

print(f"LSM boundary points used: {len(Sstar_lsm_raw)}")""",
    )
)

cells.append(
    md(
        """### 6.5 Path visualization

A random subset of simulated paths with scatter markers at the LSM stopping time illustrates where exercise tends to occur relative to the boundary.""",
    )
)

cells.append(
    code(
        """num_show = 20
path_idx = rng.choice(S_paths.shape[0], size=num_show, replace=False)
t_grid = np.linspace(0.0, T, N_STEPS + 1)

fig, ax = plt.subplots(figsize=(10, 5))
for i in path_idx:
    ax.plot(t_grid, S_paths[i], alpha=0.55, linewidth=0.9)

_, first_idx = mask_path_after_exercise(stop)
for i in path_idx:
    n_ex = int(first_idx[i])
    if n_ex < len(t_grid):
        ax.scatter(t_grid[n_ex], S_paths[i, n_ex], s=28, c="C3", zorder=5, edgecolors="k", linewidths=0.3)

ax.set_xlabel(r"Time $t$ (years)")
ax.set_ylabel(r"Spot $S_t$")
ax.set_title("Sample GBM paths under $\\mathbb{Q}$ (markers: LSM exercise)")
fig.tight_layout()
fig.savefig(FIG_DIR / "paths_lsm_exercise.png", dpi=150)
plt.show()""",
    )
)

cells.append(
    md(
        r"""## 7. Discussion

**Why prices differ slightly.** FD bias comes from grid spacing, domain truncation at $S_{\max}$, and the implicit Euler time step. LSM carries low bias from sub-optimal exercise rules estimated from finite simulations, plus Monte Carlo variance. They measure the same target but not with identical numerical error.

**Tradeoffs.** FD is efficient in low dimensions and yields a full surface and smooth boundary proxy, but scales poorly in multiple factors. LSM handles path dependence and high-dimensional models more naturally but needs many paths and careful basis design.

**Sensitivity.** Finer FD grids and larger $S_{\max}$ typically reduce spatial truncation error. More LSM paths reduce variance; more time steps can change exercise opportunity sets. Higher-degree bases can overfit; the 80th-percentile boundary is a tuning knob—higher quantiles track upper envelopes of exercised spots.

**Future improvements.** Adaptive meshing or PSOR for the LCP formulation, antithetic/control variates for LSM, confidence bands from batching paths, and cross-checks against binomial trees or benchmark parameters from literature.""",
    )
)

cells.append(
    md(
        """## 8. Conclusion

For a long-dated American put under GBM, implicit Euler finite differences and Longstaff–Schwartz Monte Carlo produce **close option values** at $S_0$, with **qualitatively similar** early-exercise boundaries once LSM exercise noise is aggregated. The side-by-side comparison highlights standard discretization and simulation tradeoffs used in derivatives pricing practice.""",
    )
)

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("Wrote", OUT)
