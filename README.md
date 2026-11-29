# American Option Pricing: FD vs. LSM

This project prices the **same American put** under **Black–Scholes–Merton (GBM)** dynamics with two standard methods—**implicit finite differences (FD)** on a spot / time-to-maturity grid and **Longstaff–Schwartz least-squares Monte Carlo (LSM)**—and compares **prices at $S_0$**, **early-exercise boundaries**, and **sample paths** with LSM exercise times. Implementation is in `src/`; `notebook/` holds the Jupyter walkthrough (parameters, comparison, figures).

## Why American options are harder

A **European** put is priced off the terminal payoff distribution only. An **American** put adds an optimal **stopping problem**: the holder chooses when to exercise. The **free boundary** $S^*(\tau)$ (where exercise becomes optimal) is unknown *a priori* and tied to the option value, so you need PDEs with constraints, dynamic programming on a tree/lattice, or simulation methods like LSM—not a single closed form like Black–Scholes for Europeans.

## What this repo compares

| | **Finite differences (FD)** | **Least-squares MC (LSM)** |
|---|-----------------------------|----------------------------|
| **Idea** | Discretize backward PDE; after each implicit step enforce $V \ge$ intrinsic (American constraint). | Simulate risk-neutral paths; backward regression of continuation value on basis functions; exercise when intrinsic wins. |
| **Strengths** | Full $(\tau,S)$ surface; smooth boundary read-off from the grid (up to discretization). | Extends naturally to path-dependent / higher-dimensional models; only needs paths + basis choice. |
| **Caveats** | Truncation at $S_{\max}$, grid error, timestep bias. | Sub-optimal exercise from finite-sample regression; Monte Carlo noise; boundary is the **level set of the fitted regression rule**, so it inherits regression and basis error. |

## Key findings (default parameters)

Defaults match the notebook (`S_0=100`, `K=110`, `r=3%`, `σ=10%`, `T=10` years, FD grid `M=600`, `N=1200`, 200,000 paths, `200` LSM steps, RNG seed `12345`). After **Kernel → Restart & Run All**, you should see prices in this ballpark:

| | |
|--:|--:|
| FD price at $S_0$ | **~10.77** |
| LSM price at $S_0$ | **~10.72** |
| Absolute gap | **~0.06** (~0.5% vs FD) |

The two methods target the same fair value but not the same numerical error; agreement within discretization + MC noise is the sanity check. The LSM boundary is read directly from its fitted exercise rule: intrinsic value equals fitted continuation. Its accuracy depends on the regression and basis choice; the smoothed 80th percentile of exercised spots is shown only as a cross-check.

## Repository layout

```text
.
├── LICENSE
├── README.md
├── requirements.txt
├── .gitignore
├── notebook/
│   └── american-options-pricing-comparison.ipynb
├── src/
│   └── american_options.py
├── scripts/
│   └── build_notebook.py
├── tests/
│   └── test_american_options.py
└── figures/
    ├── boundary_fd_vs_lsm.png    # regenerate via notebook
    └── paths_lsm_exercise.png
```

`.gitignore` already excludes common noise (`__pycache__/`, `.ipynb_checkpoints/`, `.cursor/`, `*.log`, and similar).

## How to run

Requires **Python 3.10+** (type hints in `src/`). From the **repository root** (the directory that contains `src/` and `notebook/`):

```bash
python3 -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebook/american-options-pricing-comparison.ipynb
```

Use **Kernel → Restart & Run All**. Plots are saved under `figures/` at the repo root; the first notebook cell resolves `src/` and `figures/` whether Jupyter was started from the root or from `notebook/`.

**Unit tests:**

```bash
python3 tests/test_american_options.py -v
```

**Regenerate the `.ipynb` from `scripts/build_notebook.py`** (optional; then re-run all cells):

```bash
python3 scripts/build_notebook.py
```

## Results snapshot

At default parameters, FD and LSM agree at $S_0$ within about **0.5%**. The chart compares the FD boundary with the **regression-implied LSM boundary**, computed on each date from the largest in-the-money spot where intrinsic value is at least fitted continuation. The LSM boundary lies below FD on most dates, indicating later exercise, consistent with the lower LSM price. The faint 80th-percentile curve is a cross-check on exercised spots.

<p align="center">
  <img src="figures/boundary_fd_vs_lsm.png" alt="Early exercise boundary: FD vs LSM" width="420" />
  &nbsp;&nbsp;
  <img src="figures/paths_lsm_exercise.png" alt="GBM paths with LSM exercise markers" width="420" />
</p>

## Skills demonstrated

- Risk-neutral GBM and American put payoffs
- Implicit FD + tridiagonal linear algebra for constrained PDE evolution
- Longstaff–Schwartz backward induction, polynomial basis, exercise policy
- Regression-implied exercise boundaries with `lsm_regression_exercise_boundary`
- Reproducibility: explicit seeds, single parameter block, saved figures
- Separation of **library code** (`src/`), **narrative** (`notebook/`), and **checks** (`tests/`)

## License

[MIT](LICENSE).
