"""
Section 2.3.1.2 (Goals) and 2.3.1.3 (Policy) of Chapter 2 (Choy, 2024).

- Control / is_admissible: the convex set A of admissible controls (Eq.
  2.11-2.12).
- Policy: a control as a function of (t, state) -- an element of F(X, A)
  (Sec 2.3.1.3).
- goal_contribution / terminal_liquidation: the goal-time decisions of Sec
  2.3.1.2 -- a post-tax withdrawal G_k at each non-terminal goal, and a full
  liquidation of both accounts at t_K = T.
- simulate_path_utility: one Monte Carlo sample of the total expected
  lifetime utility U_bar (Eq. 2.13). Averaging many independent samples
  (different `rng` draws) estimates E^a[U_bar] under policy `a`. This is
  independent of the HJB/Chebyshev solver built in later weeks and can be
  used to sanity-check its output against a direct simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.dynamics import simulate_step
from src.params import Investor, MarketParams


@dataclass(frozen=True)
class Control:
    """One point in A (Eq. 2.11-2.12): (pi, lambda_P, lambda_R); lambda_C, pi_B derived."""

    pi: np.ndarray
    lambda_P: float
    lambda_R: float

    @property
    def lambda_C(self) -> float:
        return 1.0 - self.lambda_P - self.lambda_R

    @property
    def pi_B(self) -> float:
        return 1.0 - self.pi.sum()


def is_admissible(control: Control, market: MarketParams, tol: float = 1e-9) -> bool:
    """Eq. 2.11-2.12: membership in the convex set A.

    A = {(pi, lambda_P, lambda_R, lambda_C):
           pi^T 1_N <= 1, pi >= 0, lambda_P in [0,1], lambda_R in [0, gamma],
           lambda_P + lambda_R + lambda_C = 1, pi^T C_PP pi <= sigma_max^2}
    lambda_C >= 0 is enforced via the Sec 2.3.1.1 requirement lambda_C in [0,1].
    """
    pi = control.pi
    if np.any(np.isnan(pi)) or np.isnan(control.lambda_P) or np.isnan(control.lambda_R):
        # NaN comparisons are always False (e.g. `np.nan < -tol` is False), so
        # without this check a NaN control would silently pass every test below.
        return False
    if np.any(pi < -tol):
        return False
    if pi.sum() > 1.0 + tol:
        return False
    if not (-tol <= control.lambda_P <= 1.0 + tol):
        return False
    if not (-tol <= control.lambda_R <= market.gamma + tol):
        return False
    if control.lambda_C < -tol:
        return False
    C_PP = market.cov[: market.n_assets, : market.n_assets]
    portfolio_variance = pi @ C_PP @ pi
    if portfolio_variance > market.sigma_max**2 + tol:
        return False
    return True


# Sec 2.3.1.3: a policy is an element of F(X, A), i.e. a function from the
# state domain X = [0,T) x R^3_{>=0} into A. GoalPolicy is the analogous
# separate decision made at each non-terminal goal time (the Ḡ_k(X(t_k))
# of Sec 2.3.1.2), optimized via a distinct convex program at each t_k
# rather than being part of the continuous-time control `a`.
Policy = Callable[[float, np.ndarray], Control]
GoalPolicy = Callable[[float, np.ndarray], float]


def goal_contribution(G_bar: float, market: MarketParams) -> float:
    """Sec 2.3.1.2: post-tax goal contribution G_k = (1 - nu_P) * Ḡ_k."""
    return (1 - market.nu_P) * G_bar


def terminal_liquidation(X_P_T: float, X_R_T: float, market: MarketParams) -> float:
    """Sec 2.3.1.2: at t_K = T, liquidate both accounts net of their taxes."""
    return (1 - market.nu_P) * X_P_T + (1 - market.nu_R) * X_R_T


def simulate_path_utility(
    investor: Investor,
    policy: Policy,
    goal_policy: GoalPolicy,
    initial_state: np.ndarray,
    dt: float,
    rng: np.random.Generator,
) -> float:
    """One Monte Carlo sample of U_bar (Eq. 2.13) under `policy` and `goal_policy`."""
    market, goals = investor.market, investor.goals
    r = market.r
    n_shocks = market.n_assets + 2

    n_steps = round(goals.T / dt)
    if not np.isclose(n_steps * dt, goals.T):
        raise ValueError("dt must evenly divide the horizon T (Eq. 2.48-2.49)")
    goal_steps = [round(tk / dt) for tk in goals.goal_times]
    if any(not np.isclose(gs * dt, tk) for gs, tk in zip(goal_steps, goals.goal_times)):
        raise ValueError("dt must evenly divide every goal time (Eq. 2.48-2.49)")

    state = np.array(initial_state, dtype=float)
    consumption_u = goals.consumption_utility()
    total_utility = 0.0
    goal_idx = 0  # index into goals.goal_times for the next non-terminal goal

    for i in range(n_steps):
        t = i * dt
        control = policy(t, state)
        if not is_admissible(control, market):
            raise ValueError(f"policy returned an inadmissible control at t={t}")

        consumption_flow = (1 - market.nu_I) * control.lambda_C * state[2]
        total_utility += np.exp(-r * t) * consumption_u(consumption_flow) * dt

        dW = rng.normal(scale=np.sqrt(dt), size=n_shocks)
        state = simulate_step(state, control.pi, control.lambda_P, control.lambda_R, market, dt, dW)

        if goal_idx < goals.K - 1 and (i + 1) == goal_steps[goal_idx]:
            t_k = goals.goal_times[goal_idx]
            G_bar = float(np.clip(goal_policy(t_k, state), 0.0, state[0]))
            state[0] -= G_bar
            u_k = goals.goal_utility(goal_idx + 1)
            total_utility += np.exp(-r * t_k) * u_k(goal_contribution(G_bar, market))
            goal_idx += 1

    funding = terminal_liquidation(state[0], state[1], market)
    total_utility += np.exp(-r * goals.T) * goals.goal_utility(goals.K)(funding)
    return total_utility


if __name__ == "__main__":
    from src.params import baseline_investor

    inv = baseline_investor()

    def no_risk_policy(t: float, state: np.ndarray) -> Control:
        return Control(pi=np.zeros(inv.market.n_assets), lambda_P=0.1, lambda_R=0.1)

    def no_withdrawal_goal_policy(t_k: float, state: np.ndarray) -> float:
        return 0.0

    rng = np.random.default_rng(0)
    initial_state = np.array([100_000.0, 20_000.0, 60_000.0])
    u = simulate_path_utility(inv, no_risk_policy, no_withdrawal_goal_policy, initial_state, dt=0.5, rng=rng)
    print("sample U_bar:", u)
