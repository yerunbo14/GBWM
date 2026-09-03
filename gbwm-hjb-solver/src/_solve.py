"""
Shared CVXPY solve helper for policy_eval.py and policy_impr.py.

No single solver is robust across this project's problem scales: the states
span dollar amounts up to ~$1e6, so different sub-problems end up with very
different coefficient scales (e.g. second-derivative basis columns shrink by
(2/d_max)^2 -- ~1e-11 -- while other columns are O(1e6)). Empirically, CLARABEL
misreports the large policy_eval QP as infeasible; SCS misreports some small
policy_impr per-node QPs as unbounded. Neither failure is real -- both
problems have a bounded, non-empty feasible region by construction (e.g. c=0
always satisfies policy_eval's constraints; policy_impr's box/quadratic
constraints are always compact). Trying solvers in sequence sidesteps this
without needing to hand-tune scaling for each call site.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import cvxpy as cp

_OK_STATUSES = frozenset({cp.OPTIMAL, cp.OPTIMAL_INACCURATE})


@dataclass(frozen=True)
class SolverAttempt:
    solver: str
    kwargs: dict = field(default_factory=dict)
    ok_statuses: frozenset = _OK_STATUSES


_DEFAULT_ATTEMPTS = tuple(SolverAttempt(s) for s in (cp.CLARABEL, cp.SCS, cp.OSQP, cp.ECOS))


def robust_solve(problem: cp.Problem, attempts: Sequence[SolverAttempt] = _DEFAULT_ATTEMPTS) -> None:
    """`attempts` lets a call site override the default try-order/kwargs/acceptance
    (e.g. policy_eval.py puts a time-boxed SCS first: its large least-squares-
    plus-many-constraints QPs are what SCS's ADMM handles fastest *when it converges
    cleanly* -- but on some real (non-placeholder) policy states, SCS's ADMM has been
    observed to grind for hours inside its own linear solve (confirmed via a stack
    sample: genuinely executing SCS's QDLDL_solve, not a hang in our code) instead of
    the ~1-3 minutes typical at this scale. A bare time_limit_secs isn't enough on its
    own to guard against that: SCS reports a time-boxed non-convergence as
    OPTIMAL_INACCURATE, the same status as a *good* early stop, so a call site that
    wants "fall through to the next solver if SCS didn't truly converge in time" has
    to pass ok_statuses={cp.OPTIMAL} for that attempt specifically.)."""
    for attempt in attempts:
        try:
            problem.solve(solver=attempt.solver, **attempt.kwargs)
        except cp.error.SolverError:
            continue
        if problem.status in attempt.ok_statuses:
            return
    raise RuntimeError(f"all solvers failed for this problem (last status={problem.status})")
