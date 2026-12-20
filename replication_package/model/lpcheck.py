"""The general model at fixed prices as a linear program: its multipliers and the cutoff of a record (used by solve/extensions.py).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gmodel import Planner, LP

TOL = 1e-9
RETRIES = [0]


class Fixed:

    def __init__(self, T, pi, Lam, kappa, mu, E, cover, U0, nu, a, lam, dK, dH, dR, b, access="pool"):
        self.T, self.pi, self.Lam, self.kappa, self.mu = T, pi, Lam, kappa, mu
        self.E, self.cover, self.U0, self.nu = E, cover, U0, nu
        self.a, self.lam, self.dK, self.dH, self.dR, self.b = a, lam, dK, dH, dR, b
        self.P = Planner(cover, E, 1.0, mu, a=a, beta=.9, cover=cover, lam=lam, dK=dK, dH=dH, dR=dR, b=b,
                         nu=nu, U0=U0, partial_access=access)
        self.sH, self.sR = self.P.sH, self.P.sR
        self.varpi = self.sR - (1 - b * dR) * self.sH
        self.grad = np.r_[pi - kappa * mu, -kappa * a, pi - kappa * (1 - lam) * mu]

    def variant(self, **ch):
        kw = dict(T=self.T, pi=self.pi, Lam=self.Lam, kappa=self.kappa, mu=self.mu, E=self.E, cover=self.cover,
                  U0=self.U0, nu=self.nu, a=self.a, lam=self.lam, dK=self.dK, dH=self.dH, dR=self.dR, b=self.b,
                  access=self.P.access)
        kw.update(ch)
        return Fixed(**kw)

    def lp(self, c, records=True, E=None):
        T = self.T
        obj = self.grad - np.r_[np.zeros(T), c * self.Lam, np.zeros(T)]
        bounds = [(0, None)] * T + ([(0, None)] if records else [(0, 0)]) * T + [(0, None)] * T
        rhs = self.P.b_rhs.copy()
        if E is not None:
            rhs[-T:] = E
        res = linprog(-obj, A_ub=self.P.B, b_ub=rhs, bounds=bounds, **LP)
        if res.status != 0:
            RETRIES[0] += 1
            for method, extra in (("highs", dict(presolve=False)), ("highs-ds", {}), ("highs-ipm", {})):
                res = linprog(-obj, A_ub=self.P.B, b_ub=rhs, bounds=bounds, method=method,
                              options=dict(LP["options"], **extra))
                if res.status == 0:
                    break
        assert res.status == 0, res.message
        y = -res.ineqlin.marginals
        u, r, v = res.x.reshape(3, T)
        return dict(V=-res.fun, u=u, r=r, v=v, a=y[:T], eta=y[T:2 * T], iota=y[2 * T:3 * T], gam=y[3 * T:],
                    gt=y[3 * T:] + self.kappa)

    def gain(self, c):
        return self.lp(c)["V"] - self.lp(0, records=False)["V"]

    def cstar_bisect(self, hi=None):
        V0 = self.lp(0, records=False)["V"]
        scale = max(1.0, abs(V0))

        def g(c):
            m = self.lp(c)
            return float(self.Lam @ m["r"]) > 1e-10 and m["V"] - V0 > -TOL * scale
        if not g(0.0):
            return 0.0
        hi = hi or 1.0
        while g(hi):
            hi *= 2
            if hi > 1e8:
                return math.inf
        lo = 0.0
        for _ in range(64):
            mid = .5 * (lo + hi)
            lo, hi = (mid, hi) if g(mid) else (lo, mid)
            if hi - lo < 1e-12 * max(1, hi):
                break
        return .5 * (lo + hi)

    def cstar_lp(self):
        return self.P.cutoff(self.grad, self.Lam)

    def dual_face_ranges(self, base):
        T = self.T
        u = base["u"]
        A = np.zeros((T, 3 * T))
        for t in range(T):
            A[t, t] = 1
            if t + 1 < T:
                A[t, t + 1] = -self.sH
            A[t, T + t] = 1
            A[t, 2 * T + t] = self.mu[t]
        g = self.grad[:T]
        rhs = np.r_[self.P.b_rhs[:T], self.P.b_rhs[2 * T:]]
        slack = rhs - np.r_[np.r_[u[0], u[1:] - self.sH * u[:-1]], u, self.mu * u]
        active = slack < 1e-9
        pos = u > 1e-10
        bounds = [(0, None if f else 0) for f in active]
        A_ub, b_ub = -A[~pos], -g[~pos]
        A_eq, b_eq = A[pos], g[pos]
        lo, hi = np.zeros(3 * T), np.zeros(3 * T)
        for i in range(3 * T):
            cvec = np.zeros(3 * T)
            cvec[i] = 1
            r1 = linprog(cvec, A_ub=A_ub if len(A_ub) else None, b_ub=b_ub if len(b_ub) else None,
                         A_eq=A_eq if len(A_eq) else None, b_eq=b_eq if len(b_eq) else None, bounds=bounds, **LP)
            r2 = linprog(-cvec, A_ub=A_ub if len(A_ub) else None, b_ub=b_ub if len(b_ub) else None,
                         A_eq=A_eq if len(A_eq) else None, b_eq=b_eq if len(b_eq) else None, bounds=bounds, **LP)
            lo[i] = r1.fun if r1.status == 0 else -np.inf
            hi[i] = -r2.fun if r2.status == 0 else np.inf
        return lo, hi

    def pure_terms(self, m, with_relative=True):
        T, lam, sR = self.T, self.lam, self.sR
        out = np.zeros(T)
        for s in range(T):
            saved = lam * sum(sR ** (t - s) * self.mu[t] * m["gt"][t] for t in range(s, T))
            rel = self.varpi * sum(sR ** (t - s - 1) * m["a"][t] for t in range(s + 1, T)) if with_relative else 0.0
            out[s] = (saved - self.a * m["gt"][s] + rel) / self.Lam[s]
        return out

    def conditions(self, m):
        T = self.T
        h = self.pi - m["iota"]
        a_next = np.r_[m["a"][1:], 0.0]
        bracket = h - (1 - self.lam) * self.mu * m["gt"] + self.b * self.sH * self.dR * a_next
        return bool((m["u"] > 1e-9).all()), bool((bracket >= -1e-10).all()), bracket
