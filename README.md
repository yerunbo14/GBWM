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
    ├── params.py    # market/tax/goal parameters (Sec 2.3.1.1, 2.3.4.1-2.3.4.2)
    ├── dynamics.py  # state-space SDE dynamics X = (X_P, X_R, X_I) (Eq. 2.3-2.10)
    └── policy.py    # admissible controls, goal decisions, lifetime utility (Sec 2.3.1.2-2.3.1.3)
```

## Installation

```bash
cd gbwm-hjb-solver
pip install -e .
```

## Status

Currently implements the model formulation layer: state dynamics, the admissible
control set, goal-time decisions, and the total expected lifetime utility
functional. The HJB derivation, Chebyshev approximation, and policy-iteration
solver are in progress.

## Acknowledgements

Thank you to Dr. Romesh Saigal (University of Michigan) for his guidance on this
project.
