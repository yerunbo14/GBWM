"""
State-space dynamics of Chapter 2 (Choy, 2024), Section 2.3.1.1.

Two layers:
- Eq. 2.3-2.6: the underlying market processes -- N correlated GBMs for the
  risky assets S(t), one for the retirement fund S_R(t), one for income
  X_I(t), and a deterministic risk-free asset B(t). These share one driving
  Brownian motion W(t) via the loading matrix Sigma (params.py). They are
  *not* part of the investor's state; they are the return-generating
  processes that 2.7-2.10 are built from.
- Eq. 2.7-2.10: the investor's financial state X(t) = [X_P(t), X_R(t),
  X_I(t)], obtained by folding the investor's controls (pi, lambda_P,
  lambda_R) into the same GBM template used above.
"""

from __future__ import annotations

import numpy as np

from src.params import MarketParams

# ---------------------------------------------------------------------------
# Eq. 2.3-2.6: shared GBM template for the underlying market processes.
# dY(t) = mu * Y(t) dt + Y(t) * sigma_row @ dW(t)
# ---------------------------------------------------------------------------


def gbm_drift(mu: float, level: float) -> float:
    """Drift of a GBM level (Eq. 2.3 risky assets, 2.4 retirement fund, 2.5 income)."""
    return mu * level


def gbm_diffusion(level: float, sigma_row: np.ndarray) -> np.ndarray:
    """Diffusion loading of a GBM level (same three equations)."""
    return level * sigma_row


def gbm_step(level: float, mu: float, sigma_row: np.ndarray, dt: float, dW: np.ndarray) -> float:
    """Exact GBM transition from t to t+dt for a process with constant (mu, sigma_row)
    over the step: level(t+dt) = level(t) * exp((mu - 0.5|sigma_row|^2)dt + sigma_row.dW).

    Always >= 0 (it's an exponential), unlike a level-space Euler step of the
    same SDE, which can go negative and needs clipping -- clipping introduces
    an upward bias (a clipped negative proposal becomes 0, which is always an
    overstatement relative to what the true process would have done).
    """
    return level * np.exp((mu - 0.5 * sigma_row @ sigma_row) * dt + sigma_row @ dW)


def risk_free_drift(r: float, B: float) -> float:
    """Eq. 2.6: dB = r B dt. Purely deterministic, no diffusion term."""
    return r * B


# ---------------------------------------------------------------------------
# Eq. 2.7-2.10: the investor's state X(t) = [X_P(t), X_R(t), X_I(t)].
# ---------------------------------------------------------------------------


def portfolio_drift(
    X_P: float, X_I: float, pi: np.ndarray, lambda_P: float, market: MarketParams
) -> float:
    """Eq. 2.7: drift of X_P -- after-tax income contribution + portfolio return."""
    pi_B = 1.0 - pi.sum()
    portfolio_return = market.r * pi_B + pi @ market.mu
    after_tax_income = (1 - market.nu_I) * lambda_P * X_I
    return portfolio_return * X_P + after_tax_income


def portfolio_diffusion(X_P: float, pi: np.ndarray, market: MarketParams) -> np.ndarray:
    """Eq. 2.8: diffusion loading of X_P, i.e. X_P * pi^T @ sigma_P."""
    return X_P * (pi @ market.sigma_P)


def retirement_drift(X_R: float, X_I: float, lambda_R: float, market: MarketParams) -> float:
    """Eq. 2.9: drift of X_R -- employer-matched contribution + fund growth.

    Note there is no (1 - nu_I) factor here: retirement contributions are
    pre-tax (Sec 2.3.1.1), unlike portfolio contributions and consumption.
    """
    return (1 + market.kappa) * lambda_R * X_I + market.mu_R * X_R


def retirement_diffusion(X_R: float, market: MarketParams) -> np.ndarray:
    """Eq. 2.9: diffusion loading of X_R, i.e. X_R * sigma_R."""
    return gbm_diffusion(X_R, market.sigma_R)


def income_drift(X_I: float, market: MarketParams) -> float:
    """Income follows its own GBM (Eq. 2.5) undisturbed by investor decisions."""
    return gbm_drift(market.mu_I, X_I)


def income_diffusion(X_I: float, market: MarketParams) -> np.ndarray:
    return gbm_diffusion(X_I, market.sigma_I)


def state_drift(
    state: np.ndarray, pi: np.ndarray, lambda_P: float, lambda_R: float, market: MarketParams
) -> np.ndarray:
    """Eq. 2.10 (drift half): [dX_P, dX_R, dX_I] as a 3-vector."""
    X_P, X_R, X_I = state
    return np.array(
        [
            portfolio_drift(X_P, X_I, pi, lambda_P, market),
            retirement_drift(X_R, X_I, lambda_R, market),
            income_drift(X_I, market),
        ]
    )


def state_diffusion(state: np.ndarray, pi: np.ndarray, market: MarketParams) -> np.ndarray:
    """Eq. 2.10 (diffusion half): 3 x (N+2) matrix G such that dX = drift dt + G dW(t).

    Eq. 2.10 writes this as a block matrix [[X_P pi^T, 0, 0], [0, X_R, 0],
    [0, 0, X_I]] times Sigma; each row here is computed directly as the
    equivalent product (e.g. X_P * pi^T @ sigma_P), which is algebraically
    identical but avoids materializing the sparse block matrix.
    """
    X_P, X_R, X_I = state
    return np.vstack(
        [
            portfolio_diffusion(X_P, pi, market),
            retirement_diffusion(X_R, market),
            income_diffusion(X_I, market),
        ]
    )


def simulate_step(
    state: np.ndarray,
    pi: np.ndarray,
    lambda_P: float,
    lambda_R: float,
    market: MarketParams,
    dt: float,
    dW: np.ndarray,
) -> np.ndarray:
    """One step of Eq. 2.10, from t to t+dt.

    Each component of X is GBM-like multiplicative growth, plus, for X_P and
    X_R, an additive contribution flow funded by income (Eq. 2.7, 2.9). The
    multiplicative part is simulated exactly via `gbm_step` (constant
    coefficients over the step); the additive deposit is a simple forward
    (Euler) increment using the start-of-step X_I. Both pieces are always
    >= 0 by construction (kappa, nu_I <= 1, lambda_P/lambda_R >= 0, X_I >= 0),
    so X(t+dt) is always in R^3_{>=0} (Sec 2.3.1.1) with no clipping needed.

    dW should be an (N+2,)-length draw with covariance dt * I (i.e.
    rng.normal(scale=sqrt(dt), size=N+2)).
    """
    X_P, X_R, X_I = state
    pi_B = 1.0 - pi.sum()
    portfolio_return = market.r * pi_B + pi @ market.mu
    sigma_P_pi = pi @ market.sigma_P

    X_I_next = gbm_step(X_I, market.mu_I, market.sigma_I, dt, dW)
    X_R_next = gbm_step(X_R, market.mu_R, market.sigma_R, dt, dW) + (1 + market.kappa) * lambda_R * X_I * dt
    X_P_next = gbm_step(X_P, portfolio_return, sigma_P_pi, dt, dW) + (1 - market.nu_I) * lambda_P * X_I * dt

    return np.array([X_P_next, X_R_next, X_I_next])


if __name__ == "__main__":
    from src.params import baseline_investor

    inv = baseline_investor()
    state = np.array([500_000.0, 100_000.0, 60_000.0])
    pi = np.array([0.3, 0.4])
    print("drift:", state_drift(state, pi, lambda_P=0.1, lambda_R=0.1, market=inv.market))
    print("diffusion:\n", state_diffusion(state, pi, inv.market))
