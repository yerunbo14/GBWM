"""
Full-resolution baseline solve (Sec 2.3.4): the paper-scale Chebyshev basis
(m=30 expanded nodes, degree 6, per dimension -- matching chebyshev.py's and
goal_contribution.py's own __main__ demos), dt=1.0 year, n_iterations=5.

Long-running (hours) -- meant to be launched in the background. Progress is
printed per time step (solve_baseline(..., verbose=True)) so it can be
monitored via the output log. Saves the full segment solutions to
notebooks/results/baseline_full.pkl for later plotting / Monte Carlo
cross-validation (via src/policy_interp.py), so the solve only has to run once.
"""

import pickle
import time
from pathlib import Path

from src.chebyshev import ChebyshevBasis3D, ChebyshevGrid
from src.params import baseline_investor
from src.run_baseline import solve_baseline

if __name__ == "__main__":
    inv = baseline_investor()
    basis = ChebyshevBasis3D(
        grids=(
            ChebyshevGrid(30, 1_000_000.0),
            ChebyshevGrid(30, 1_000_000.0),
            ChebyshevGrid(30, 200_000.0),
        ),
        degrees=(6, 6, 6),
    )

    checkpoint_dir = Path(__file__).parent / "results" / "checkpoints"
    print(f"nodes={basis.nodes.shape[0]}, coeffs={basis.n_coeffs}", flush=True)
    t0 = time.time()
    segments = solve_baseline(
        inv, basis, dt=1.0, n_iterations=5, n_jobs=-1, verbose=True, checkpoint_dir=checkpoint_dir
    )
    elapsed = time.time() - t0
    print(f"solved in {elapsed / 3600:.2f}h ({elapsed:.0f}s)", flush=True)

    out_path = Path(__file__).parent / "results" / "baseline_full.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({"investor": inv, "basis": basis, "dt": 1.0, "segments": segments}, f)
    print(f"saved to {out_path}", flush=True)
