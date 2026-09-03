# GBWM: Goals-Based Wealth Management via HJB PDEs

An implementation of the continuous-time Goals-Based Wealth Management (GBWM) model
from Chapter 2 of Jeffrey S. Choy's dissertation, *Studies in Financial Frontiers*
(University of Michigan, 2024) — included in this repo as
[`jeffchoy_1.pdf`](jeffchoy_1.pdf).

The model formulates a client's lifetime financial planning problem — sequential
consumption goals plus a retirement goal, funded by a portfolio, a separate
employer-matched retirement account, and a stochastic income — as a sequence of
continuous-time stochastic control problems solved via Hamilton-Jacobi-Bellman
(HJB) PDEs, approximated with Chebyshev polynomials and policy iteration.

## Project structure

```
gbwm-hjb-solver/
└── src/
    ├── params.py           # market/tax/goal parameters (Sec 2.3.1.1, 2.3.4.1-2.3.4.2)
    ├── dynamics.py         # state-space SDE dynamics X = (X_P, X_R, X_I) (Eq. 2.3-2.10)
    ├── policy.py           # admissible controls, goal decisions, lifetime utility (Sec 2.3.1.2-2.3.1.3),
    │                       # and a Monte Carlo simulator (simulate_path_utility) independent of the solver below
    ├── chebyshev.py        # expanded-node Chebyshev basis, tensor product over (X_P, X_R, X_I) (Eq. 2.45-2.58)
    ├── policy_eval.py      # policy evaluation: fit the value function under a fixed policy (Eq. 2.59)
    ├── policy_impr.py      # policy improvement: re-optimize the policy under a fixed value function (Eq. 2.60)
    ├── solver.py           # policy iteration (alternates the two above) + backward time-stepping over one segment
    ├── goal_contribution.py# the goal-time withdrawal decision that links segments together (Eq. 2.16, Assumption 1)
    ├── run_baseline.py     # chains all K segments into one full backward solve, t=T down to t=0
    ├── policy_interp.py    # fits the solver's per-node optimal policy into a continuous Policy callable,
    │                       # so simulate_path_utility can cross-validate the actual optimized policy
    └── _solve.py           # shared CVXPY solver fallback/robustness logic
└── notebooks/
    └── run_full_baseline.py # long-running script that solves the paper's real-scale baseline instance
```

## Installation

```bash
cd gbwm-hjb-solver
pip install -e .
```

## Status

The full pipeline described in Sections 2.3.1-2.3.4 is implemented and tested:
state dynamics, the admissible control set, the Chebyshev value-function
approximation, the policy-evaluation/policy-improvement iteration, the goal-time
withdrawal decision that chains goal segments together, and a full K-segment
backward solve from retirement back to t=0. A separate policy-interpolation
module lets the solver's output be cross-validated by direct Monte Carlo
simulation — an independent code path from the HJB/Chebyshev machinery.

An independent adversarial review (treating the existing code/tests as
unverified claims and re-deriving from the source PDF) surfaced and led to
fixes for: a stale value/policy pairing in the iteration loop, an upward bias
from clipping negative Euler proposals instead of simulating GBM exactly, and
missing tolerance checks around the paper's own concavity/shape constraints.

Numerically, fitting the value function at the paper's real resolution (tens of
thousands of Chebyshev nodes) is a badly-scaled least-squares QP — the
coefficients spread across roughly ten orders of magnitude because the state
variables span from $0 to $1,000,000. Off-the-shelf conic solvers handle this
inconsistently (misreporting feasible/bounded problems as infeasible/unbounded
at this scale, or converging orders of magnitude slower depending on how close
the current policy iterate is to the admissible set's boundary), so the solver
call is wrapped in a multi-solver fallback with per-attempt time/iteration
budgets rather than trusting any single solver's status blindly.

**In progress:** solving the paper's baseline investor at full resolution
(m=30 expanded nodes, degree 6, per state dimension; dt=1 year) is running via
`notebooks/run_full_baseline.py`, checkpointing every completed time step so a
multi-hour solve can resume rather than restart after an interruption. Once
complete, the next step is producing the paper's benchmark figures (efficient
frontiers / policy plots) for a project poster.

## Testing

Every module has genuine test coverage, not just smoke tests: closed-form and
degenerate-case checks (e.g. zero-excess-return implies zero risk exposure,
risk-free-only growth matches exactly), Monte Carlo regression tests against
known distributional means, and shape-constraint checks against the paper's
own theorems. Run with `pytest` from `gbwm-hjb-solver/`.

## Acknowledgements

Thank you to Dr. Romesh Saigal (University of Michigan) for his guidance on this
project.
