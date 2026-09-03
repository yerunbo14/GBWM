"""
Bridges the node-wise policy arrays produced by solve_baseline/solve_segment
(discrete: one (pi*, lambda_P*, lambda_R*) per Chebyshev node, per time step)
to the Policy/GoalPolicy callables policy.py's simulate_path_utility needs
(continuous: any (t, state) pair) -- so the actual HJB-optimized policy, not a
hand-picked placeholder, can be cross-validated by direct Monte Carlo simulation.

Approach: fit each control component to the *same* tensor-product Chebyshev
basis used for the value function, via the same least-squares regression
policy_eval.py already uses on the (intentionally overdetermined, Eq 2.50-2.54)
node grid. This gives a smooth function of state, evaluable off-node.

The continuous-time control additionally needs projection back into the
admissible set A (Eq 2.11-2.12): node values are exactly admissible by
construction (solve_policy_improvement's own constraints), but the smooth
fit's off-node interpolation/extrapolation isn't.
"""

from __future__ import annotations

import numpy as np

from src.chebyshev import ChebyshevBasis3D
from src.params import MarketParams
from src.policy import Control


def _fit_component(basis: ChebyshevBasis3D, X: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Least-squares Chebyshev coefficients c such that basis.evaluate(X, c) ~ values."""
    Phi = basis.basis_matrix(X)
    c_flat, *_ = np.linalg.lstsq(Phi, values, rcond=None)
    return c_flat.reshape(basis.shape)


def _project_to_admissible(pi: np.ndarray, lambda_P: float, lambda_R: float, market: MarketParams) -> Control:
    """Clip/rescale an off-node interpolated control back into A (Eq 2.11-2.12)."""
    pi = np.clip(pi, 0.0, None)
    lambda_P = float(np.clip(lambda_P, 0.0, 1.0))
    lambda_R = float(np.clip(lambda_R, 0.0, market.gamma))
    if lambda_P + lambda_R > 1.0:
        scale = 1.0 / (lambda_P + lambda_R)
        lambda_P *= scale
        lambda_R *= scale

    if pi.sum() > 1.0:
        pi = pi / pi.sum()
    C_PP = market.cov[: market.n_assets, : market.n_assets]
    variance = float(pi @ C_PP @ pi)
    if variance > market.sigma_max**2:
        pi = pi * (market.sigma_max / np.sqrt(variance))

    return Control(pi=pi, lambda_P=lambda_P, lambda_R=lambda_R)


class InterpolatedPolicy:
    """A Policy (Callable[[float, np.ndarray], Control]) built from the per-time-step
    node arrays solve_baseline/solve_segment produce. `policies` must be keyed by
    every t in an evenly-spaced dt grid (as solve_segment/merge_policies produce)."""

    def __init__(
        self,
        basis: ChebyshevBasis3D,
        market: MarketParams,
        policies: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]],
        X: np.ndarray,
        dt: float,
    ):
        self._basis = basis
        self._market = market
        self._dt = dt
        self._t0 = min(policies)
        self._n_steps = len(policies)
        self._d_max = np.array([g.d_max for g in basis.grids])

        self._coeffs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for t, (pi_star, lambda_P_star, lambda_R_star) in policies.items():
            idx = round((t - self._t0) / dt)
            pi_coeffs = np.stack(
                [_fit_component(basis, X, pi_star[:, j]) for j in range(pi_star.shape[1])]
            )
            lambda_P_coeffs = _fit_component(basis, X, lambda_P_star)
            lambda_R_coeffs = _fit_component(basis, X, lambda_R_star)
            self._coeffs[idx] = (pi_coeffs, lambda_P_coeffs, lambda_R_coeffs)

    def __call__(self, t: float, state: np.ndarray) -> Control:
        idx = round((t - self._t0) / self._dt)
        idx = min(max(idx, 0), self._n_steps - 1)  # clamp: simulate_path_utility never queries outside [0,T)
        pi_coeffs, lambda_P_coeffs, lambda_R_coeffs = self._coeffs[idx]

        X_query = np.clip(np.asarray(state, dtype=float), 0.0, self._d_max).reshape(1, 3)
        pi = np.array([self._basis.evaluate(X_query, pc)[0] for pc in pi_coeffs])
        lambda_P = float(self._basis.evaluate(X_query, lambda_P_coeffs)[0])
        lambda_R = float(self._basis.evaluate(X_query, lambda_R_coeffs)[0])
        return _project_to_admissible(pi, lambda_P, lambda_R, self._market)


class InterpolatedGoalPolicy:
    """A GoalPolicy (Callable[[float, np.ndarray], float]) built from the per-goal-time
    node arrays (G*_k) solve_baseline produces. simulate_path_utility already clips its
    result into [0, X_P] (Eq 2.16's own feasible range), so no projection is needed here."""

    def __init__(self, basis: ChebyshevBasis3D, goal_stars: dict[float, np.ndarray], X: np.ndarray):
        self._basis = basis
        self._d_max = np.array([g.d_max for g in basis.grids])
        self._coeffs = {t: _fit_component(basis, X, G_star) for t, G_star in goal_stars.items()}

    def __call__(self, t_k: float, state: np.ndarray) -> float:
        c = self._coeffs[t_k]
        X_query = np.clip(np.asarray(state, dtype=float), 0.0, self._d_max).reshape(1, 3)
        return float(self._basis.evaluate(X_query, c)[0])


if __name__ == "__main__":
    from src.chebyshev import ChebyshevGrid
    from src.params import baseline_investor
    from src.policy import is_admissible
    from src.run_baseline import merge_goal_stars, merge_policies, solve_baseline

    inv = baseline_investor()
    basis = ChebyshevBasis3D(
        grids=(ChebyshevGrid(6, 1_000_000.0), ChebyshevGrid(6, 1_000_000.0), ChebyshevGrid(6, 200_000.0)),
        degrees=(3, 3, 3),
    )
    segments = solve_baseline(inv, basis, dt=2.5, n_iterations=2, n_jobs=4)
    policy = InterpolatedPolicy(basis, inv.market, merge_policies(segments), basis.nodes, dt=2.5)
    goal_policy = InterpolatedGoalPolicy(basis, merge_goal_stars(segments, inv.goals), basis.nodes)

    off_node_state = np.array([437_123.0, 81_555.0, 62_310.0])
    control = policy(2.5, off_node_state)
    print("off-node control:", control, "admissible:", is_admissible(control, inv.market))
    print("off-node goal withdrawal at t=10:", goal_policy(10.0, off_node_state))
