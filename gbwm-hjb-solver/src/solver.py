"""
Policy iteration solver (Sec 2.3.3): alternate policy evaluation (Eq 2.59) and
policy improvement (Eq 2.60) at each time step, then step backward through a
goal segment's time grid (Eq 2.48-2.49).

Scope: solving ONE segment given its terminal boundary value (F_k(t_k,X), i.e.
Phi_k(X;V_{k+1}) once goal_contribution.py exists). Chaining the K segments
together through Phi_k is a separate, later piece.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from src.chebyshev import ChebyshevBasis3D
from src.params import Investor
from src.policy_eval import solve_policy_evaluation
from src.policy_impr import solve_policy_improvement


def solve_policy_iteration(
    basis: ChebyshevBasis3D,
    investor: Investor,
    X: np.ndarray,
    F_next: np.ndarray,
    dt: float,
    n_iterations: int = 5,
    pi_init: np.ndarray | None = None,
    lambda_P_init: np.ndarray | None = None,
    lambda_R_init: np.ndarray | None = None,
    n_jobs: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Alternate Eq 2.59 <-> Eq 2.60 `n_iterations` times at one time step.

    Returns (c, pi_star, lambda_P_star, lambda_R_star) for this time step, with
    c always the value function evaluated under the exact policy returned
    alongside it (an extra evaluation after the last improvement makes this
    so -- without it, c would be one half-step stale: evaluated under the
    policy that existed *before* the final improvement, not the one returned).
    """
    n = X.shape[0]
    pi_hat = pi_init if pi_init is not None else np.zeros((n, investor.market.n_assets))
    lambda_P_hat = lambda_P_init if lambda_P_init is not None else np.zeros(n)
    lambda_R_hat = lambda_R_init if lambda_R_init is not None else np.zeros(n)

    for _ in range(n_iterations):
        c = solve_policy_evaluation(basis, investor, X, pi_hat, lambda_P_hat, lambda_R_hat, F_next, dt)
        pi_hat, lambda_P_hat, lambda_R_hat = solve_policy_improvement(basis, investor, X, c, n_jobs=n_jobs)

    c = solve_policy_evaluation(basis, investor, X, pi_hat, lambda_P_hat, lambda_R_hat, F_next, dt)
    return c, pi_hat, lambda_P_hat, lambda_R_hat


def solve_segment(
    basis: ChebyshevBasis3D,
    investor: Investor,
    X: np.ndarray,
    terminal_value: np.ndarray,
    t_start: float,
    t_end: float,
    dt: float,
    n_iterations: int = 5,
    n_jobs: int = -1,
    verbose: bool = False,
    checkpoint_dir: Path | None = None,
) -> tuple[dict[float, np.ndarray], dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Backward time-stepping across one goal segment [t_start, t_end) (Eq 2.48-2.49).

    `terminal_value` is F_k(t_end, X) -- the segment's boundary condition. Each
    time step is warm-started from the previous (later) step's converged policy.

    If `checkpoint_dir` is given, each completed step's (c, pi_hat, lambda_P_hat,
    lambda_R_hat) is pickled there immediately, and any matching checkpoints
    already on disk for this segment's time grid are loaded instead of
    re-solved -- a multi-hour backward solve shouldn't have to restart from t_end
    after a crash (or a solver stall) partway through.

    Returns (coeffs, policies), each keyed by t in {t_start, t_start+dt, ..., t_end-dt}.
    """
    n_steps = round((t_end - t_start) / dt)
    if not np.isclose(n_steps * dt, t_end - t_start):
        raise ValueError("dt must evenly divide the segment length (Eq 2.48-2.49)")

    coeffs: dict[float, np.ndarray] = {}
    policies: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    F_next = terminal_value
    pi_hat = lambda_P_hat = lambda_R_hat = None
    for i in range(n_steps, 0, -1):
        t = t_start + (i - 1) * dt
        checkpoint_path = checkpoint_dir / f"t_{t:.4f}.pkl" if checkpoint_dir is not None else None

        if checkpoint_path is not None and checkpoint_path.exists():
            with open(checkpoint_path, "rb") as f:
                c, pi_hat, lambda_P_hat, lambda_R_hat = pickle.load(f)
            if verbose:
                print(f"  t={t:.2f} loaded from checkpoint ({i}/{n_steps} steps remaining)", flush=True)
        else:
            step_t0 = time.time()
            c, pi_hat, lambda_P_hat, lambda_R_hat = solve_policy_iteration(
                basis, investor, X, F_next, dt, n_iterations, pi_hat, lambda_P_hat, lambda_R_hat, n_jobs
            )
            if verbose:
                print(f"  t={t:.2f} done in {time.time() - step_t0:.1f}s ({i}/{n_steps} steps remaining)", flush=True)
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, "wb") as f:
                    pickle.dump((c, pi_hat, lambda_P_hat, lambda_R_hat), f)

        coeffs[t] = c
        policies[t] = (pi_hat, lambda_P_hat, lambda_R_hat)
        F_next = basis.evaluate(X, c)

    return coeffs, policies


if __name__ == "__main__":
    from src.chebyshev import ChebyshevGrid
    from src.params import baseline_investor

    inv = baseline_investor()
    basis = ChebyshevBasis3D(
        grids=(ChebyshevGrid(5, 1_000_000.0), ChebyshevGrid(5, 1_000_000.0), ChebyshevGrid(5, 200_000.0)),
        degrees=(2, 2, 2),
    )
    X = basis.nodes
    terminal_value = np.minimum(X[:, 0] + X[:, 1], 1_000_000.0)  # placeholder until Phi_k exists

    coeffs, policies = solve_segment(basis, inv, X, terminal_value, t_start=0.0, t_end=1.0, dt=0.5, n_iterations=3, n_jobs=4)
    for t in sorted(coeffs):
        pi_hat, lambda_P_hat, lambda_R_hat = policies[t]
        print(f"t={t}: mean pi={pi_hat.mean(axis=0)}, mean lambda_P={lambda_P_hat.mean():.3f}, mean lambda_R={lambda_R_hat.mean():.3f}")
