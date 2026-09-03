"""
Chebyshev polynomial approximation of the value function (Sec 2.3.3.1, Eq 2.45-2.58).

The Chebyshev polynomials themselves (Eq 2.45-2.47) are numpy's
`numpy.polynomial.chebyshev` -- no need to reimplement the recurrence or hand
-derive derivative formulas (which are singular at the interval endpoints).
What's paper-specific and implemented here is: (1) the "expanded" node
placement that forces the domain boundary into the node set (Eq 2.50-2.54),
and (2) the tensor-product basis over (X_P, X_R, X_I) (Eq 2.55-2.58).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import chebyshev as C


@dataclass(frozen=True)
class ChebyshevGrid:
    """Expanded Chebyshev nodes for one spatial dimension, over [0, d_max] (Eq 2.50-2.54)."""

    m: int
    d_max: float

    def __post_init__(self) -> None:
        # m=1 makes z1 = -cos(pi/2) = 0, dividing by zero in `delta` below;
        # d_max<=0 collapses every node onto the same point, making the basis
        # singular. Both are silent NaN/Inf without this check, not a loud error.
        if self.m < 2:
            raise ValueError(f"m must be >= 2 (got {self.m}): a single node can't support a fit")
        if self.d_max <= 0:
            raise ValueError(f"d_max must be > 0 (got {self.d_max})")

    @property
    def delta(self) -> float:
        z1 = -np.cos(np.pi / (2 * self.m))  # first standard Chebyshev node (i=1)
        return (z1 + 1) * self.d_max / (-2 * z1)

    @property
    def nodes(self) -> np.ndarray:
        """The m node positions in [0, d_max], with the endpoints included exactly."""
        i = np.arange(1, self.m + 1)
        z = -np.cos((2 * i - 1) * np.pi / (2 * self.m))
        return self.to_y(z)

    def to_y(self, z: np.ndarray) -> np.ndarray:
        return (z + 1) * (self.d_max + 2 * self.delta) / 2 - self.delta

    def to_z(self, y: np.ndarray) -> np.ndarray:
        return 2 * (y + self.delta) / (self.d_max + 2 * self.delta) - 1


def _univariate_basis(y: np.ndarray, grid: ChebyshevGrid, degree: int, order: int) -> np.ndarray:
    """T_0..T_degree (or their `order`-th y-derivative) at points y. Shape (len(y), degree+1)."""
    z = grid.to_z(y)
    coefs = np.eye(degree + 1)
    if order > 0:
        coefs = C.chebder(coefs, m=order)
    values = C.chebval(z, coefs).T  # (degree+1, len(y)) -> (len(y), degree+1)
    dz_dy = 2 / (grid.d_max + 2 * grid.delta)  # z(y) is affine, so d^n(z)/dy^n = dz_dy^n
    return values * dz_dy**order


@dataclass(frozen=True)
class ChebyshevBasis3D:
    """Tensor-product Chebyshev basis over (X_P, X_R, X_I) (Eq 2.55-2.58).

    Coefficient arrays are shape (dP+1, dR+1, dI+1), axes ordered (P, R, I);
    flattening with `.reshape(-1)` (C order) matches `basis_matrix`'s column order.
    """

    grids: tuple[ChebyshevGrid, ChebyshevGrid, ChebyshevGrid]  # (P, R, I)
    degrees: tuple[int, int, int]  # (dP, dR, dI)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(d + 1 for d in self.degrees)

    @property
    def n_coeffs(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nodes(self) -> np.ndarray:
        """All (mP*mR*mI, 3) grid points {(y1,y2,y3) | y1 in y_P, y2 in y_R, y3 in y_I}."""
        yP, yR, yI = (g.nodes for g in self.grids)
        P, R, I = np.meshgrid(yP, yR, yI, indexing="ij")
        return np.stack([P.ravel(), R.ravel(), I.ravel()], axis=1)

    def basis_matrix(self, X: np.ndarray, orders: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        """Design matrix Phi with Phi[i, j] = (d^|orders| / dX^orders) of basis function j at point X[i].

        orders=(0,0,0) -> values; (1,0,0) -> d/dX_P; (2,0,0) -> d^2/dX_P^2;
        (1,1,0) -> d^2/(dX_P dX_R); etc. Shape (len(X), n_coeffs).
        """
        VP, VR, VI = (
            _univariate_basis(X[:, i], self.grids[i], self.degrees[i], orders[i]) for i in range(3)
        )
        n = X.shape[0]
        tensor = VP[:, :, None, None] * VR[:, None, :, None] * VI[:, None, None, :]
        return tensor.reshape(n, -1)

    def evaluate(
        self, X: np.ndarray, c: np.ndarray, orders: tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        """F_hat(X; c) (or a derivative of it, per `orders`) at each point in X."""
        return self.basis_matrix(X, orders) @ c.reshape(-1)


if __name__ == "__main__":
    basis = ChebyshevBasis3D(
        grids=(ChebyshevGrid(30, 1_000_000.0), ChebyshevGrid(30, 1_000_000.0), ChebyshevGrid(30, 200_000.0)),
        degrees=(6, 6, 6),
    )
    print("nodes shape:", basis.nodes.shape)  # (27000, 3)
    print("n_coeffs:", basis.n_coeffs)  # 343
