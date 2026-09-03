"""
Financial-mathematical model of Chapter 2 (Choy, 2024): "Robo-Advising: Optimal
Goals-Based Wealth and Retirement Planning".

This module implements the *definitions*, not the solver:
- MarketParams:  Section 2.3.1.1 -- the market (risky assets, retirement fund,
  income) and the investor's controls / tax rules.
- GoalParams:    Section 2.3.1.2 / 2.3.4.2 -- goal times, targets, priorities,
  and the piecewise-linear utility functions u_k.
- baseline_investor(): Section 2.3.4.1 / 2.3.4.2 -- the paper's numerical
  baseline instance (real historical asset stats, not illustrative).

State vector:      X(t) = [X_P(t), X_R(t), X_I(t)]   (Eq. 2.10)
Decision vector:   pi(t) in [0,1]^N (portfolio weights, long-only),
                    lambda(t) = (lambda_P, lambda_R, lambda_C) (income split)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarketParams:
    """Section 2.3.1.1: the market and the investor's tax / contribution rules."""

    asset_names: tuple[str, ...]   # names of the N risky portfolio assets
    mu: np.ndarray                 # (N,) risky asset drifts, mu_i > r
    mu_R: float                    # retirement fund drift
    mu_I: float                    # income drift (income growth rate)
    cov: np.ndarray                # (N+2, N+2) covariance C = Sigma @ Sigma.T
                                    # ordered [risky assets..., retirement, income]
    r: float                       # risk-free rate
    kappa: float                   # employer retirement match factor
    gamma: float                   # max retirement contribution proportion (of income)
    sigma_max: float               # max portfolio volatility (Sec 2.3.4.1 constraint)
    nu_I: float                    # income tax rate (applied to portfolio+consumption, not retirement)
    nu_P: float                    # portfolio withdrawal tax rate
    nu_R: float                    # retirement withdrawal tax rate

    def __post_init__(self) -> None:
        n = len(self.asset_names)
        assert self.mu.shape == (n,), "mu must have one drift per risky asset"
        assert self.cov.shape == (n + 2, n + 2), "cov must be (N+2, N+2): assets, retirement, income"
        assert np.allclose(self.cov, self.cov.T), "cov must be symmetric"

    @property
    def n_assets(self) -> int:
        return len(self.asset_names)

    @property
    def sigma(self) -> np.ndarray:
        """Sigma such that Sigma @ Sigma.T = cov (Eq. 2.1-2.2), via Cholesky."""
        return np.linalg.cholesky(self.cov)

    @property
    def sigma_P(self) -> np.ndarray:
        """First N rows of Sigma: diffusion loadings of the risky assets."""
        return self.sigma[: self.n_assets, :]

    @property
    def sigma_R(self) -> np.ndarray:
        """Row N: diffusion loading of the retirement fund."""
        return self.sigma[self.n_assets, :]

    @property
    def sigma_I(self) -> np.ndarray:
        """Row N+1: diffusion loading of income."""
        return self.sigma[self.n_assets + 1, :]


def linear_capped_utility(target: float, weight: float):
    """u(x) = weight * min(x / target, 1), the paper's Eq. 2.65-2.67 form.

    Uses np.minimum (not the min() builtin) so u works elementwise on arrays,
    not just scalars -- needed for the batched node evaluation in policy_eval.py.
    """

    def u(x):
        return weight * np.minimum(x / target, 1.0)

    return u


@dataclass(frozen=True)
class GoalParams:
    """Section 2.3.1.2 / 2.3.4.2: goal times, targets, priorities, and utilities."""

    T: float                       # retirement / terminal horizon, in years
    goal_times: tuple[float, ...]  # t_1 < t_2 < ... < t_{K-1} < t_K = T
    goal_targets: tuple[float, ...]    # phi_1, ..., phi_K (phi_K is the retirement target)
    goal_weights: tuple[float, ...]    # alpha_1, ..., alpha_K (relative goal importance)
    consumption_target: float      # phi_C, annual consumption target
    consumption_weight: float      # alpha_C = r / (e^{rT} - 1), Eq. 2.68

    def __post_init__(self) -> None:
        assert self.goal_times[-1] == self.T, "last goal time must equal the horizon T"
        assert len(self.goal_times) == len(self.goal_targets) == len(self.goal_weights)
        if self.T <= 0:
            raise ValueError(f"T must be > 0 (got {self.T})")
        if any(t <= 0 for t in self.goal_times) or list(self.goal_times) != sorted(set(self.goal_times)):
            raise ValueError(f"goal_times must be positive and strictly increasing (got {self.goal_times})")
        if any(target <= 0 for target in self.goal_targets):
            # a target of 0 makes u_k(x) = weight*min(x/0, 1) divide by zero (Eq 2.65-2.67)
            raise ValueError(f"goal_targets must all be > 0 (got {self.goal_targets})")
        if any(w < 0 for w in self.goal_weights):
            raise ValueError(f"goal_weights must be >= 0 (got {self.goal_weights})")
        if self.consumption_target <= 0:
            raise ValueError(f"consumption_target must be > 0 (got {self.consumption_target})")
        if self.consumption_weight < 0:
            raise ValueError(f"consumption_weight must be >= 0 (got {self.consumption_weight})")

    @property
    def K(self) -> int:
        return len(self.goal_times)

    def goal_utility(self, k: int) -> callable:
        """u_k(x), 1-indexed, Eq. 2.65-2.67."""
        return linear_capped_utility(self.goal_targets[k - 1], self.goal_weights[k - 1])

    def consumption_utility(self) -> callable:
        """u_tilde_k(x), Eq. 2.68 (same for every k)."""
        return linear_capped_utility(self.consumption_target, self.consumption_weight)


@dataclass(frozen=True)
class Investor:
    """A full problem instance: market + goals."""

    market: MarketParams
    goals: GoalParams


def baseline_investor() -> Investor:
    """
    Section 2.3.4.1 (The Baseline Investor) + 2.3.4.2 (Utility Functions).

    Asset order in `cov` is [$TLT, $SPY, $VFIFX, income], estimated from
    2007-2022 annual log-returns (Eq. 2.62-2.64). $TLT/$SPY are the two
    portfolio assets (N=2); $VFIFX is the retirement fund; the last row/col
    is the investor's income.

    Note: the paper's printed goal targets (phi_1..phi_3) are recovered from
    the normalization denominators in the utility functions (Eq. 2.65-2.67),
    i.e. (250_000, 500_000, 1_000_000) -- matching the plain-text description
    "$250,000 expense in ten years and a $500,000 expense in twenty years"
    and a $1,000,000 retirement target.
    """
    r = 0.03

    # nu_I is *not* the statutory tax rate alone. Per Eq. 2.7/2.68, nu_I is
    # whatever fraction of gross income never reaches the lambda_P/lambda_R/
    # lambda_C decision -- it multiplies (1 - nu_I) onto portfolio contributions
    # and consumption only (not retirement, Eq. 2.9 has no such factor). The
    # paper folds two distinct, non-optimizable deductions into this one symbol:
    # a statutory income tax, and an assumed mandatory necessities expense out of
    # what's left. Sec 3.3.1 makes the same 15%/50% assumption explicit and
    # states it leaves "42.5% of gross income" free -- i.e. 1 - nu_I = 0.425.
    statutory_income_tax_rate = 0.15
    necessities_share_of_net_pay = 0.50
    nu_I = 1 - (1 - statutory_income_tax_rate) * (1 - necessities_share_of_net_pay)

    market = MarketParams(
        asset_names=("$TLT", "$SPY"),
        mu=np.array([0.0361, 0.0819]),
        mu_R=0.0602,
        mu_I=0.02,
        cov=np.array(
            [
                [0.0335, -0.0050, -0.0053, -0.0037],
                [-0.0050, 0.0371, 0.0335, 0.0058],
                [-0.0053, 0.0335, 0.0312, 0.0058],
                [-0.0037, 0.0058, 0.0058, 0.0120],
            ]
        ),
        r=r,
        kappa=1.0,
        gamma=0.10,
        sigma_max=0.15,
        nu_I=nu_I,  # == 0.575
        nu_P=0.15,  # 2023 IRS capital gains rate -- a separate tax, coincidentally also 15%
        nu_R=0.0,
    )

    T = 40.0
    goals = GoalParams(
        T=T,
        goal_times=(10.0, 20.0, T),
        goal_targets=(250_000.0, 500_000.0, 1_000_000.0),
        goal_weights=(0.25, 0.5, 1.0),
        consumption_target=60_000.0,
        consumption_weight=r / (np.exp(r * T) - 1),
    )

    return Investor(market=market, goals=goals)


if __name__ == "__main__":
    inv = baseline_investor()
    print("Sigma (Cholesky factor of cov):\n", inv.market.sigma)
    print("sigma_P (portfolio asset loadings):\n", inv.market.sigma_P)
    print("sigma_R (retirement fund loading):\n", inv.market.sigma_R)
    print("sigma_I (income loading):\n", inv.market.sigma_I)
    for k in range(1, inv.goals.K + 1):
        u_k = inv.goals.goal_utility(k)
        print(f"u_{k}(target) = {u_k(inv.goals.goal_targets[k - 1])}")
