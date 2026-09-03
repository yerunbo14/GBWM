"""
Policy evaluation (Sec 2.3.3.1, Eq 2.59): given a fixed policy, fit Chebyshev
coefficients minimizing the HJB-PDE residual (Theorem 2) at every node, subject
to the shape constraints (nonnegativity, monotonicity, concavity) that Theorem 1
guarantees the true value function satisfies.

Because F_hat(X; c) and its derivatives are linear in c (Sec 2.3.3.1), the
residual is affine in c and this is a convex least-squares problem -- solved
here as a CVXPY QP so the shape constraints can be enforced directly.

The objective is built as a small quad_form(c, A.T @ A) + linear term, not
cp.sum_squares(A @ c + b), even though they're mathematically identical (up to
a constant that doesn't affect the argmin c). At the paper's real resolution,
A has one row per node (tens of thousands) but only a few hundred columns
(one per basis coefficient); cp.sum_squares expands that into a second-order
cone as large as A's row count, which is what makes interior-point solvers
(CLARABEL) slow here, and makes SCS's ADMM converge slowly too. Precomputing
the (small, coefficient x coefficient) Gram matrix ourselves via numpy/BLAS
and handing CVXPY a plain quadratic form sidesteps that blow-up -- this
brought SCS from ~200s down to ~5s on a 3375-node/125-coefficient instance,
with the shape constraints still satisfied to ~1e-12, well inside the
tolerances the rest of the pipeline (e.g. policy_impr.py's concavity check)
expects.

That speed isn't unconditional, though: on some real (non-placeholder) policy
states encountered during an actual backward solve, SCS's ADMM has been
observed to take hours instead of minutes on this same reformulated problem --
worse conditioning from a genuinely-optimized (rather than flat) policy makes
its linear-system subproblem much harder, even though the problem *size*
hasn't changed. So the SCS attempt below is time- and iteration-boxed, and
required to reach full cp.OPTIMAL (not just OPTIMAL_INACCURATE -- see
src/_solve.py) to be accepted; otherwise robust_solve falls through to
CLARABEL, which is slower on average here but far less sensitive to
conditioning (interior-point iteration counts don't blow up the way ADMM's
can), giving a bounded worst case per node instead of an unbounded one.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from src._solve import SolverAttempt, robust_solve
from src.chebyshev import ChebyshevBasis3D, ChebyshevGrid
from src.params import Investor

_SOLVER_ATTEMPTS = (
    SolverAttempt(
        cp.SCS,
        kwargs={"time_limit_secs": 600.0, "max_iters": 50_000},
        ok_statuses=frozenset({cp.OPTIMAL}),
    ),
    SolverAttempt(cp.CLARABEL),
    SolverAttempt(cp.OSQP),
    SolverAttempt(cp.ECOS),
)

# every (d/dXP, d/dXR, d/dXI) order combination Eq 2.59 needs
_ORDERS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]


def solve_policy_evaluation(
    basis: ChebyshevBasis3D,
    investor: Investor,
    X: np.ndarray,
    pi_hat: np.ndarray,
    lambda_P_hat: np.ndarray,
    lambda_R_hat: np.ndarray,
    F_next: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Solve Eq 2.59 for the coefficients c, shaped like `basis.shape`.

    X: (n, 3) nodes the residual/constraints are enforced at (normally basis.nodes).
    pi_hat, lambda_P_hat, lambda_R_hat: the fixed policy, one row per node in X.
    F_next: (n,) value estimate at t + dt (or Phi_k at a segment boundary).
    """
    market, goals = investor.market, investor.goals
    N = market.n_assets
    C_PP, C_PR, C_PI = market.cov[:N, :N], market.cov[:N, N], market.cov[:N, N + 1]
    C_RR, C_II, C_RI = market.cov[N, N], market.cov[N + 1, N + 1], market.cov[N, N + 1]

    XP, XR, XI = X[:, 0], X[:, 1], X[:, 2]
    pi_B = 1.0 - pi_hat.sum(axis=1)
    portfolio_return = market.r * pi_B + pi_hat @ market.mu
    lambda_C_hat = 1.0 - lambda_P_hat - lambda_R_hat

    # coefficients of each F_hat derivative term in the HJB-PDE (Theorem 2), under the fixed policy
    drift_P = portfolio_return * XP + (1 - market.nu_I) * lambda_P_hat * XI
    drift_R = market.mu_R * XR + (1 + market.kappa) * lambda_R_hat * XI
    drift_I = market.mu_I * XI
    quad_PP = 0.5 * XP**2 * np.einsum("ni,ij,nj->n", pi_hat, C_PP, pi_hat)
    quad_RR = 0.5 * XR**2 * C_RR
    quad_II = 0.5 * XI**2 * C_II
    cross_PR = XP * XR * (pi_hat @ C_PR)
    cross_PI = XP * XI * (pi_hat @ C_PI)
    cross_RI = XR * XI * C_RI
    consumption_flow = (1 - market.nu_I) * lambda_C_hat * XI

    Phi = {orders: basis.basis_matrix(X, orders) for orders in _ORDERS}

    # residual = b + A @ c, affine in c since F_hat and its derivatives are (Phi @ c)
    A = (
        (-1 / dt - market.r) * Phi[(0, 0, 0)]
        + drift_P[:, None] * Phi[(1, 0, 0)]
        + drift_R[:, None] * Phi[(0, 1, 0)]
        + drift_I[:, None] * Phi[(0, 0, 1)]
        + quad_PP[:, None] * Phi[(2, 0, 0)]
        + quad_RR[:, None] * Phi[(0, 2, 0)]
        + quad_II[:, None] * Phi[(0, 0, 2)]
        + cross_PR[:, None] * Phi[(1, 1, 0)]
        + cross_PI[:, None] * Phi[(1, 0, 1)]
        + cross_RI[:, None] * Phi[(0, 1, 1)]
    )
    b = F_next / dt + goals.consumption_utility()(consumption_flow)

    c = cp.Variable(basis.n_coeffs)
    origin_basis = basis.basis_matrix(np.zeros((1, 3)))
    constraints = [
        Phi[(0, 0, 0)] @ c >= 0,  # value function nonnegative
        Phi[(1, 0, 0)] @ c >= 0,
        Phi[(0, 1, 0)] @ c >= 0,
        Phi[(0, 0, 1)] @ c >= 0,  # monotone nondecreasing
        Phi[(2, 0, 0)] @ c <= 0,
        Phi[(0, 2, 0)] @ c <= 0,
        Phi[(0, 0, 2)] @ c <= 0,  # concave (Theorem 1)
        origin_basis @ c == 0,  # no value with nothing in any account
    ]
    # ||Ac + b||^2 = c^T(A^T A)c + 2(A^T b)^T c + const; the const term doesn't
    # depend on c, so it's dropped (only c.value is used below, never problem.value).
    gram = A.T @ A
    linear = 2.0 * (A.T @ b)
    problem = cp.Problem(cp.Minimize(cp.quad_form(c, gram, assume_PSD=True) + linear @ c), constraints)
    robust_solve(problem, attempts=_SOLVER_ATTEMPTS)  # see src/_solve.py and the module docstring above
    if c.value is None:
        raise RuntimeError(f"policy evaluation failed to solve (status={problem.status})")
    return c.value.reshape(basis.shape)


if __name__ == "__main__":
    from src.params import baseline_investor

    inv = baseline_investor()
    basis = ChebyshevBasis3D(
        grids=(ChebyshevGrid(10, 2_000_000.0), ChebyshevGrid(10, 2_000_000.0), ChebyshevGrid(10, 300_000.0)),
        degrees=(3, 3, 3),
    )
    X = basis.nodes
    n = X.shape[0]
    pi_hat = np.full((n, inv.market.n_assets), 0.1)
    lambda_P_hat = np.full(n, 0.1)
    lambda_R_hat = np.full(n, 0.1)
    F_next = np.zeros(n)
    c = solve_policy_evaluation(basis, inv, X, pi_hat, lambda_P_hat, lambda_R_hat, F_next, dt=0.5)
    print("coefficients shape:", c.shape)
    print("value at a sample node:", basis.evaluate(X[:1], c))
