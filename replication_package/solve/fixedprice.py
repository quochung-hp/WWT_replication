"""Fixed-price stock-flow economies: the cutoff by linear program and by bisection.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from gmodel import Planner, LP


class FixedSF:
    def __init__(self, T, mu, E, pi, b, Lam, Q, N, U1, theta=1.0, thR=1.0, lam=1.0, kappa=None, close_records=True,
                 successor="handoff", nu=None, dK=0.0):
        self.T = T
        self.mu, self.pi, self.b, self.Lam = (np.asarray(x, float) for x in (mu, pi, b, Lam))
        self.Q, self.N = np.asarray(Q, float), np.asarray(N, float)
        self.kappa = np.zeros(T) if kappa is None else np.asarray(kappa, float)
        self.theta, self.thR, self.lam = float(theta), float(thR), float(lam)
        cover = np.minimum(self.N, self.Q)
        self.P = Planner(cover, np.asarray(E, float) / theta, 1.0, self.mu, a=thR / theta, beta=0.9, cover=cover, lam=lam,
                         dK=dK, nu=nu, U0=U1, law="stockflow", Q=self.Q, successor=successor, close_records=close_records)
        P, mu_, kap = self.P, self.mu, self.kappa
        if successor == "handoff":
            gu, gy = self.pi, -self.b - kap
        else:
            gu, gy = self.pi - self.b * mu_, -kap
        self.grad = np.r_[gu, -kap * P.a, self.pi - self.b * mu_ - kap * P.phi * mu_, gy]

    def lp(self, c, records=True, E=None):
        T, P = self.T, self.P
        obj = self.grad - np.r_[np.zeros(T), c * self.Lam, np.zeros(2 * T)]
        bounds = [(0, None)] * T + ([(0, None)] if records else [(0, 0)]) * T + [(0, None)] * (2 * T)
        rhs = P.b_rhs.copy()
        if E is not None:
            rhs[P.rows["mentor"]] = np.asarray(E, float) / self.theta
        res = linprog(-obj, A_ub=P.B, b_ub=rhs, bounds=bounds, **LP)
        assert res.status == 0, res.message
        d = -res.ineqlin.marginals
        u, r, v, y = res.x.reshape(4, T)
        rows = P.rows
        return dict(V=-res.fun, u=u, r=r, v=v, y=y, a=d[rows["keep"]], w=d[rows["teach"]], eta=d[rows["access"]],
                    iota=d[rows["positions"]], gam=d[rows["mentor"]] / self.theta, x=res.x)

    def cstar_lp(self):
        return self.P.cutoff(self.grad, self.Lam)

    def cstar_bisect(self, hi, tol=1e-6, iters=60, rec=1e-7):
        lo = 0.0
        if float(self.Lam @ self.lp(0.0)["r"]) <= rec:
            return 0.0
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if float(self.Lam @ self.lp(mid)["r"]) > rec:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)
