"""
Chain the K goal segments together through Phi_k (Sec 2.3.2.1, Assumption 1:
F_k(t_k,X) = Phi_k(X;F_{k+1})) into one full backward solve, from retirement
(t=T) back to t=0. This is the top-level orchestration -- everything it calls
(solve_segment, solve_goal_contribution_batch, terminal_boundary_value) was
already built and tested independently.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.chebyshev import ChebyshevBasis3D
from src.goal_contribution import solve_goal_contribution_batch, terminal_boundary_value
from src.params import GoalParams, Investor
from src.solver import solve_segment


@dataclass
class SegmentSolution:
    coeffs: dict[float, np.ndarray]  # t -> Chebyshev coefficients, F_k(t, .)
    policies: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]  # t -> (pi*, lambda_P*, lambda_R*)
    goal_star: np.ndarray | None  # G*_k at this segment's boundary time t_k (None for k=K, pure liquidation)


def solve_baseline(
    investor: Investor,
    basis: ChebyshevBasis3D,
    dt: float,
    n_iterations: int = 5,
    n_jobs: int = -1,
    verbose: bool = False,
    checkpoint_dir: Path | None = None,
) -> dict[int, SegmentSolution]:
    """Solve all K segments backward. Returns {k: SegmentSolution} for k=1..K."""
    goals = investor.goals
    X = basis.nodes
    K = goals.K

    def t_of(k: int) -> float:
        return 0.0 if k == 0 else goals.goal_times[k - 1]

    segments: dict[int, SegmentSolution] = {}
    boundary_value = terminal_boundary_value(X, investor.market, goals.goal_utility(K))
    goal_star = None  # no withdrawal decision at the terminal (retirement) boundary

    for k in range(K, 0, -1):
        t_start, t_end = t_of(k - 1), t_of(k)
        if verbose:
            print(f"segment {k}: solving [{t_start}, {t_end})", flush=True)
        segment_checkpoint_dir = checkpoint_dir / f"segment_{k}" if checkpoint_dir is not None else None
        coeffs, policies = solve_segment(
            basis, investor, X, boundary_value, t_start, t_end, dt, n_iterations, n_jobs,
            verbose=verbose, checkpoint_dir=segment_checkpoint_dir,
        )
        segments[k] = SegmentSolution(coeffs=coeffs, policies=policies, goal_star=goal_star)

        if k > 1:
            # Phi_{k-1}: this segment's value at its own start time t_{k-1} becomes
            # V_{(k-1)+1} for the goal-time optimization feeding the next segment
            goal_star, boundary_value = solve_goal_contribution_batch(
                X, basis, coeffs[t_start], investor.market, goals.goal_utility(k - 1), n_jobs=n_jobs
            )

    return segments


def merge_policies(segments: dict[int, SegmentSolution]) -> dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Union of every segment's per-time-step policy dict into one full-horizon
    dict. Segments partition [0,T) into disjoint time grids, so this is a plain
    merge with no key collisions -- input to policy_interp.InterpolatedPolicy."""
    merged: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for seg in segments.values():
        merged.update(seg.policies)
    return merged


def merge_goal_stars(segments: dict[int, SegmentSolution], goals: GoalParams) -> dict[float, np.ndarray]:
    """{t_k: G*_k} for every non-terminal goal k (Sec 2.3.1.2): segment k's
    goal_star is the withdrawal decision made at goal time t_k = goal_times[k-1]
    -- input to policy_interp.InterpolatedGoalPolicy."""
    return {
        goals.goal_times[k - 1]: seg.goal_star for k, seg in segments.items() if seg.goal_star is not None
    }


if __name__ == "__main__":
    import time

    from src.chebyshev import ChebyshevGrid
    from src.params import baseline_investor

    inv = baseline_investor()
    basis = ChebyshevBasis3D(
        grids=(ChebyshevGrid(6, 1_000_000.0), ChebyshevGrid(6, 1_000_000.0), ChebyshevGrid(6, 200_000.0)),
        degrees=(3, 3, 3),
    )
    t0 = time.time()
    segments = solve_baseline(inv, basis, dt=2.5, n_iterations=2, n_jobs=4)
    print(f"solved in {time.time()-t0:.1f}s")
    for k in sorted(segments):
        seg = segments[k]
        print(f"segment {k}: {len(seg.coeffs)} time steps, goal_star is None: {seg.goal_star is None}")
