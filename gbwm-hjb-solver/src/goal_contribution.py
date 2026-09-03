"""
Goal contribution (Sec 2.3.1.2, Eq 2.16): at a non-terminal goal time t_k, solve
for how much to withdraw from the portfolio towards the goal versus carrying
forward into the next segment. This is what produces Phi_k, the terminal
boundary condition solve_segment needs to solve segment k.

The retirement goal (k=K) isn't an optimization -- the investor just liquidates
both accounts (Sec 2.3.1.2) -- see `terminal_boundary_value` below.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar

from src.chebyshev import ChebyshevBasis3D
from src.params import MarketParams
from src.policy import terminal_liquidation


def solve_goal_contribution(
    XP: float, XR: float, XI: float,
    basis_next: ChebyshevBasis3D, c_next: np.ndarray,
    market: MarketParams, u_k: Callable[[np.ndarray], np.ndarray],
) -> tuple[float, float]:
    """Eq 2.16 at a single state: max_{G_k in [0,(1-nu_P)XP]} u_k(G_k) + V_{k+1}(post-withdrawal state).

    Concave (u_k and V_{k+1} both concave, Theorem 1), so a bounded 1D search
    is exact -- no risk of a spurious local optimum.
    Returns (G_k_star, phi_k_value).
    """
    G_max = (1 - market.nu_P) * XP
    if G_max <= 0:
        state = np.array([[XP, XR, XI]])
        return 0.0, float(u_k(0.0) + basis_next.evaluate(state, c_next)[0])

    def neg_objective(G_k: float) -> float:
        G_bar = G_k / (1 - market.nu_P)
        state = np.array([[XP - G_bar, XR, XI]])
        return -(u_k(G_k) + basis_next.evaluate(state, c_next)[0])

    result = minimize_scalar(neg_objective, bounds=(0.0, G_max), method="bounded")
    return float(result.x), float(-result.fun)


def solve_goal_contribution_batch(
    X: np.ndarray, basis_next: ChebyshevBasis3D, c_next: np.ndarray,
    market: MarketParams, u_k: Callable[[np.ndarray], np.ndarray], n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Eq 2.16 at every state in X (nodes are independent, so run in parallel).
    Returns (G_k_star, phi_k_value), each shape (n,)."""
    results = Parallel(n_jobs=n_jobs)(
        delayed(solve_goal_contribution)(X[i, 0], X[i, 1], X[i, 2], basis_next, c_next, market, u_k)
        for i in range(X.shape[0])
    )
    G_star = np.array([r[0] for r in results])
    phi = np.array([r[1] for r in results])
    return G_star, phi


def terminal_boundary_value(
    X: np.ndarray, market: MarketParams, u_K: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Sec 2.3.1.2: at t_K=T there's no choice -- both accounts are liquidated.
    F_K(T,X) = u_K((1-nu_P)X_P + (1-nu_R)X_R)."""
    funding = terminal_liquidation(X[:, 0], X[:, 1], market)
    return u_K(funding)


if __name__ == "__main__":
    import time

    from src.chebyshev import ChebyshevGrid
    from src.params import baseline_investor

    inv = baseline_investor()
    basis = ChebyshevBasis3D(
        grids=(ChebyshevGrid(30, 1_000_000.0), ChebyshevGrid(30, 1_000_000.0), ChebyshevGrid(30, 200_000.0)),
        degrees=(6, 6, 6),
    )
    X = basis.nodes
    c_next = np.zeros(basis.shape)  # placeholder V_{k+1}
    u_k = inv.goals.goal_utility(1)

    t0 = time.time()
    G_star, phi = solve_goal_contribution_batch(X[:2000], basis, c_next, inv.market, u_k)
    print(f"2000 nodes: {time.time()-t0:.2f}s, G_star range [{G_star.min():.0f}, {G_star.max():.0f}]")
