"""Checks for payoff, linear algebra helpers, FD shapes, and LSM sanity."""
import sys
import unittest
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from american_options import (  # noqa: E402
    american_put_finite_difference,
    lsm_american_put,
    lsm_regression_exercise_boundary,
    payoff_put,
    poly_basis,
    simulate_gbm_paths,
    solve_tridiag,
)

SMALL_PATHS = 2_000
SMALL_STEPS = 20


class TestAmericanOptions(unittest.TestCase):
    def test_payoff_put(self):
        self.assertEqual(payoff_put(90.0, 100.0), 10.0)
        self.assertEqual(payoff_put(120.0, 100.0), 0.0)
        x = np.array([80.0, 100.0, 120.0])
        np.testing.assert_array_equal(payoff_put(x, 100.0), [20.0, 0.0, 0.0])

    def test_solve_tridiag_identity(self):
        n = 5
        b = np.ones(n)
        d = np.arange(1, n + 1, dtype=float)
        x = solve_tridiag(np.zeros(n - 1), b, np.zeros(n - 1), d)
        np.testing.assert_allclose(x, d)

    def test_solve_tridiag_simple(self):
        a = np.array([-1.0, -1.0])
        b = np.array([2.0, 2.0, 2.0])
        c = np.array([-1.0, -1.0])
        d = np.array([1.0, 0.0, 0.0])
        x = solve_tridiag(a, b, c, d)
        np.testing.assert_allclose(x, [3.0 / 4.0, 1.0 / 2.0, 1.0 / 4.0])

    def test_poly_basis_shape(self):
        x = np.array([1.0, 2.0, 3.0])
        B = poly_basis(x, degree=2)
        self.assertEqual(B.shape, (3, 3))
        np.testing.assert_allclose(B[:, 0], 1.0)
        np.testing.assert_allclose(B[:, 1], x)

    def test_fd_output_shapes_and_american_ge_european(self):
        M, N = 80, 60
        tau, S, V_eur, V_am, intrinsic = american_put_finite_difference(
            K=100.0, r=0.05, sigma=0.25, T=1.0, M=M, N=N
        )
        self.assertEqual(tau.shape, (N + 1,))
        self.assertEqual(S.shape, (M + 1,))
        self.assertEqual(V_am.shape, (N + 1, M + 1))
        self.assertEqual(V_eur.shape, V_am.shape)
        # American value dominates European on the full surface (numerical tolerance)
        self.assertTrue(np.all(V_am >= V_eur - 1e-9))
        # Intrinsic is a lower bound for American
        self.assertTrue(np.all(V_am + 1e-9 >= intrinsic))

    def test_lsm_price_positive_and_order_of_magnitude(self):
        rng = np.random.default_rng(42)
        S_paths = simulate_gbm_paths(
            S0=100.0, r=0.05, sigma=0.3, T=1.0, n_steps=40, n_paths=8_000, rng=rng
        )
        dt = 1.0 / 40
        price, _, _, _ = lsm_american_put(S_paths, K=100.0, r=0.05, dt=dt, basis_degree=2)
        self.assertGreater(price, 0.0)
        # ATM-ish put on 1Y should not exceed strike
        self.assertLess(price, 100.0)

    def test_simulate_gbm_paths_shape_and_positivity(self):
        rng = np.random.default_rng(7)
        n_steps = SMALL_STEPS
        S_paths = simulate_gbm_paths(
            S0=50.0, r=0.02, sigma=0.15, T=0.5, n_steps=n_steps, n_paths=SMALL_PATHS, rng=rng
        )
        self.assertEqual(S_paths.shape, (SMALL_PATHS, n_steps + 1))
        np.testing.assert_allclose(S_paths[:, 0], 50.0)
        self.assertTrue(np.all(S_paths > 0))

    def test_lsm_regression_boundary(self):
        K, T = 100.0, 1.0
        dt = T / 40
        S_paths = simulate_gbm_paths(
            S0=100.0, r=0.05, sigma=0.3, T=T, n_steps=40, n_paths=8_000,
            rng=np.random.default_rng(42),
        )
        _, _, _, coefs = lsm_american_put(
            S_paths, K=K, r=0.05, dt=dt, basis_degree=2
        )
        tau, Sstar = lsm_regression_exercise_boundary(coefs, K, T, dt)

        self.assertIsInstance(tau, np.ndarray)
        self.assertIsInstance(Sstar, np.ndarray)
        self.assertGreater(len(tau), 0)
        self.assertEqual(tau.shape, Sstar.shape)
        self.assertTrue(np.all(np.diff(tau) >= 0))
        self.assertTrue(np.all(Sstar < K))
        self.assertTrue(np.all(Sstar > 0))
        for tau_n, spot in zip(tau, Sstar):
            n = int(round((T - tau_n) / dt))
            coef = coefs[n]
            self.assertIsNotNone(coef)
            continuation = (poly_basis(np.array([spot]), len(coef) - 1) @ coef)[0]
            self.assertGreaterEqual(K - spot + 1e-9, continuation)

    def test_lsm_exactly_one_exercise_indicator_per_path(self):
        rng = np.random.default_rng(99)
        n_steps = SMALL_STEPS
        T = 0.5
        S_paths = simulate_gbm_paths(
            S0=100.0, r=0.03, sigma=0.2, T=T, n_steps=n_steps, n_paths=SMALL_PATHS, rng=rng
        )
        dt = T / n_steps
        _price, ex_idx, stop, _ = lsm_american_put(
            S_paths, K=100.0, r=0.03, dt=dt, basis_degree=2
        )
        np.testing.assert_array_equal(stop.sum(axis=1), 1)
        self.assertTrue(np.all((ex_idx >= 0) & (ex_idx <= n_steps)))


if __name__ == "__main__":
    unittest.main()
