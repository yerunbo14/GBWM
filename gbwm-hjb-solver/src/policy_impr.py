"""
Policy improvement (Sec 2.3.3.1, Eq 2.60): given a fixed value function estimate
F_hat(.;c), re-optimize (pi, lambda_P, lambda_R) independently at every node by
maximizing H (Theorem 2). Each node is a small convex QP, solved in parallel
since nodes don't depend on each other.

Convexity here relies on F_hat being concave (Theorem 1) -- if policy_eval's
concavity constraints (d^2/dX_P^2 F_hat <= 0) were violated, the quad_form term
below would flip non-convex and CVXPY would raise a DCPError.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
from joblib import Parallel, delayed

from src._solve import robust_solve
from src.chebyshev import ChebyshevBasis3D
from src.params import Investor, MarketParams


def _solve_at_node(
    yP: float, yR: float, yI: float, dP: float, dR: float, dPP: float, dPR: float, dPI: float,
    market: MarketParams, consumption_target: float, consumption_weight: float,
) -> tuple[np.ndarray, float, float]:
    N = market.n_assets
    C_PP = market.cov[:N, :N]
    C_PR = market.cov[:N, N]
    C_PI = market.cov[:N, N + 1]

    pi = cp.Variable(N)
    lambda_P = cp.Variable()
    lambda_R = cp.Variable()
    lambda_C = 1 - lambda_P - lambda_R

    consumption_u = consumption_weight * cp.minimum(
        (1 - market.nu_I) * lambda_C * yI / consumption_target, 1.0
    )
    objective = (
        -consumption_u
        - dP * ((market.mu - market.r) @ pi * yP + (1 - market.nu_I) * lambda_P * yI)
        - dR * (1 + market.kappa) * lambda_R * yI
        - 0.5 * dPP * yP**2 * cp.quad_form(pi, C_PP)
        - dPR * yP * yR * (C_PR @ pi)
        - dPI * yP * yI * (C_PI @ pi)
    )
    constraints = [
        lambda_P + lambda_R <= 1,
        cp.sum(pi) <= 1,
        lambda_R <= market.gamma,
        cp.quad_form(pi, C_PP) <= market.sigma_max**2,
        pi >= 0,
        lambda_P >= 0,
        lambda_R >= 0,
    ]
    problem = cp.Problem(cp.Minimize(objective), constraints)
    robust_solve(problem)  # see src/_solve.py -- no single solver is reliable at every scale here
    if pi.value is None:
        raise RuntimeError(f"policy improvement failed to solve (status={problem.status})")
    return pi.value, float(lambda_P.value), float(lambda_R.value)


def solve_policy_improvement(
    basis: ChebyshevBasis3D,
    investor: Investor,
    X: np.ndarray,
    c: np.ndarray,
    n_jobs: int = -1,
    concavity_violation_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eq 2.60 at every node in X. Returns (pi_star (n,N), lambda_P_star (n,), lambda_R_star (n,))."""
    dP = basis.evaluate(X, c, orders=(1, 0, 0))
    dR = basis.evaluate(X, c, orders=(0, 1, 0))
    dPP_raw = basis.evaluate(X, c, orders=(2, 0, 0))
    # policy_eval's concavity constraint only holds to solver tolerance, not exactly,
    # so a little positive slack here is expected noise. A violation bigger than
    # that tolerance means the constraint isn't actually being enforced -- fail
    # loudly instead of silently clamping away a real bug.
    max_violation = float(np.max(dPP_raw))
    if max_violation > concavity_violation_tol:
        raise RuntimeError(
            f"d^2F/dX_P^2 <= 0 (Theorem 1 concavity) is violated by {max_violation:.3e}, "
            f"which exceeds the expected solver-tolerance noise floor "
            f"({concavity_violation_tol:.1e}). This looks like a real concavity "
            f"violation from policy_eval, not floating-point slack -- investigate "
            f"before trusting downstream results."
        )
    dPP = np.minimum(dPP_raw, 0.0)
    dPR = basis.evaluate(X, c, orders=(1, 1, 0))
    dPI = basis.evaluate(X, c, orders=(1, 0, 1))

    market, goals = investor.market, investor.goals
    results = Parallel(n_jobs=n_jobs)(
        delayed(_solve_at_node)(
            X[i, 0], X[i, 1], X[i, 2], dP[i], dR[i], dPP[i], dPR[i], dPI[i],
            market, goals.consumption_target, goals.consumption_weight,
        )
        for i in range(X.shape[0])
    )
    pi_star = np.array([r[0] for r in results])
    lambda_P_star = np.array([r[1] for r in results])
    lambda_R_star = np.array([r[2] for r in results])
    return pi_star, lambda_P_star, lambda_R_star


if __name__ == "__main__":
    from src.chebyshev import ChebyshevGrid
    from src.params import baseline_investor
    from src.policy_eval import solve_policy_evaluation

    inv = baseline_investor()
    basis = ChebyshevBasis3D(
        grids=(ChebyshevGrid(6, 1_000_000.0), ChebyshevGrid(6, 1_000_000.0), ChebyshevGrid(6, 200_000.0)),
        degrees=(3, 3, 3),
    )
    X = basis.nodes
    n = X.shape[0]
    c = solve_policy_evaluation(
        basis, inv, X,
        pi_hat=np.full((n, inv.market.n_assets), 0.1),
        lambda_P_hat=np.full(n, 0.1),
        lambda_R_hat=np.full(n, 0.1),
        F_next=np.zeros(n),
        dt=0.5,
    )
    pi_star, lambda_P_star, lambda_R_star = solve_policy_improvement(basis, inv, X, c, n_jobs=4)
    print("pi_star sample:", pi_star[:3])
    print("lambda_P_star sample:", lambda_P_star[:3])
    print("lambda_R_star sample:", lambda_R_star[:3])
