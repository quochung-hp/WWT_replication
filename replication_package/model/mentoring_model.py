"""The relay solved directly: one-class economies with records, their welfare and cutoffs.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

logging.getLogger("__cvxpy__").setLevel(logging.ERROR)
import cvxpy as cp

warnings.filterwarnings("ignore", message="Solution may be inaccurate")

__all__ = ["OneClass", "TwoClass", "solve_one", "solve_two", "ce_gain", "ce_loss",
           "cutoff_formula", "cutoff_bisect", "cutoff_bisect_gain", "japan_entrants", "replace",
           "JP_BIRTHS", "JP_BIRTHS_EXPERT", "JP_COHORT_LABELS", "NBAR", "EXTRA"]

try:
    import cvxpy.cvxcore.python.cvxcore
    _SOLVE_KW: dict = {}
except ImportError:
    _SOLVE_KW = {"canon_backend": cp.SCIPY_CANON_BACKEND}

CLARABEL_TOL = dict(tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, tol_ktratio=1e-10, max_iter=500)
SCS_TOL = dict(eps_abs=1e-10, eps_rel=1e-10, max_iters=2_000_000)


def _solve(prob: cp.Problem, scs: bool = False) -> None:
    if scs:
        prob.solve(solver=cp.SCS, **SCS_TOL, **_SOLVE_KW)
        return
    prob.solve(solver=cp.CLARABEL, **CLARABEL_TOL, **_SOLVE_KW)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"solver status {prob.status}")


JP_BIRTHS_EXPERT = 2_091_983
JP_BIRTHS = (1_221_585,
             1_062_530,
               840_835,
               716_323,
               570_193,
               474_523)
JP_COHORT_LABELS = ("1990", "2005", "2020", "2035", "2050", "2065")
NBAR = JP_BIRTHS[4] / JP_BIRTHS[5]
EXTRA = 12


def japan_entrants(extra: int = EXTRA, nbar: float = NBAR, pad: bool = False) -> tuple:
    N = [2 * b / JP_BIRTHS_EXPERT for b in JP_BIRTHS]
    if pad:
        return tuple(N + [N[-1]])
    for _ in range(extra):
        N.append(N[-1] / nbar)
    return tuple(N)


@dataclass(frozen=True)
class OneClass:
    N: tuple
    kappa: tuple | None = None
    E: tuple | None = None
    Q0: float = 1.0
    N0: float = 2.0
    theta: float = 1.0
    theta_R: float = 1.0
    c: float = 0.0
    p: float = 1.0
    ell: float = 0.5
    tau: float = 0.1
    g: float = 0.05
    H: float = 1.0
    k: float = 1.0
    alpha: float = 0.6
    beta: float = 0.97 ** 15
    zeta: float = 1 - 0.97 ** 15
    terminal: str = "abandon"
    delta_R: float = 0.0
    xi: float = 0.0
    m2: float | None = None
    goods_extra: tuple | None = None
    p_R: float | None = None
    tau_R: float | None = None
    reversible: bool = False

    @property
    def quality(self) -> bool:
        return self.p_R is not None or self.tau_R is not None

    @property
    def T(self) -> int:
        return len(self.N)

    def K1(self) -> float:
        FK = 1 / self.beta - 1 + self.zeta
        KL = ((1 - self.alpha) * self.k / (self.alpha * FK)) ** (1 / self.alpha)
        return KL * self.N0 * (self.H - self.tau - self.ell)

    def mentor_capacity(self) -> np.ndarray:
        if self.E is not None:
            return np.asarray(self.E, float)
        kap = np.ones(self.T) if self.kappa is None else np.asarray(self.kappa, float)
        return self.theta * kap * np.minimum(np.asarray(self.N, float), self.Q0)


def _discounts(beta, N):
    return np.array([beta ** t * N[t] for t in range(len(N))])


def solve_one(e: OneClass, records: bool = True, fix_r=None, scs: bool = False) -> dict:
    T, N = e.T, np.asarray(e.N, float)
    E = None if e.m2 is not None else e.mentor_capacity()
    K1 = e.K1()
    u = cp.Variable(T, nonneg=True); v = cp.Variable(T, nonneg=True)
    r = cp.Variable(T, nonneg=True); z = cp.Variable(T, nonneg=True)
    C = cp.Variable(T, pos=True); K = cp.Variable(T, nonneg=True)
    L = cp.Variable(T, nonneg=True); F = cp.Variable(T)
    Kin = [K1] + [K[t - 1] for t in range(1, T)]
    trans, acc, op, cap, teach, goods, irr = [], [], [], [], [], [], []
    cons = []
    if e.quality:
        zv = cp.Variable(T, nonneg=True)
        pR = e.p if e.p_R is None else e.p_R
        tR = e.tau if e.tau_R is None else e.tau_R
        opv = []
    if e.goods_extra is not None and len(e.goods_extra) != T:
        raise ValueError("goods_extra needs one entry per date")
    for t in range(T):
        U = e.Q0 if t == 0 else u[t - 1]
        if t == 0:
            R = 0
        elif e.delta_R == 0.0:
            R = cp.sum(r[:t])
        else:
            R = sum((1 - e.delta_R) ** (t - s) * r[s] for s in range(t))
        q = u[t] + v[t]
        trans.append(u[t] + r[t] <= U)
        acc.append(v[t] <= R + r[t])
        if e.quality:
            op.append(z[t] <= u[t]); opv.append(zv[t] <= v[t])
        else:
            op.append(z[t] <= q)
        cap.append(q <= N[t])
        if e.m2 is None:
            teach.append(e.theta * u[t] + e.theta_R * r[t] <= E[t])
        else:
            pool = e.Q0 if t == 0 else u[t - 1] + v[t - 1]
            teach.append(e.theta * u[t] + e.theta_R * r[t] <= e.m2 * pool)
        if e.quality:
            cons.append(L[t] == e.H * N[t] - e.tau * u[t] - tR * v[t] - e.ell * (z[t] + zv[t]))
            skilled = e.p * z[t] + pR * zv[t]
        else:
            cons.append(L[t] == e.H * N[t] - e.tau * q - e.ell * z[t])
            skilled = e.p * z[t]
        cons.append(F[t] <= (e.k / e.alpha) * cp.geo_mean(cp.hstack([L[t], Kin[t]]),
                                                          [e.alpha, 1 - e.alpha]))
        disp = e.xi * (e.theta * u[t] + e.theta_R * r[t]) if e.xi else 0
        if e.goods_extra is not None:
            disp = disp + float(e.goods_extra[t])
        if t < T - 1:
            inv = K[t] - (1 - e.zeta) * Kin[t]
            goods.append(C[t] + inv + e.g * q + e.c * r[t] + disp <= skilled + F[t])
            if not e.reversible:
                irr.append(inv >= 0)
        else:
            salvage = (1 - e.zeta) * Kin[t] if e.terminal == "liquidate" else 0
            goods.append(C[t] + e.g * q + e.c * r[t] + disp <= skilled + F[t] + salvage)
            cons.append(K[t] == 0)
    cons += trans + acc + op + cap + teach + goods + irr
    if e.quality:
        cons += opv
    if not records:
        cons += [r == 0, v == 0]
    if fix_r is not None:
        cons.append(r == np.maximum(np.asarray(fix_r, float), 0) * (1 - 1e-7))
    obj = sum(e.beta ** t * N[t] * cp.log(C[t] / N[t]) for t in range(T))
    prob = cp.Problem(cp.Maximize(obj), cons)
    _solve(prob, scs=scs)

    dual = lambda cs: np.array([float(np.asarray(x.dual_value).ravel()[0]) for x in cs])
    out = dict(W=prob.value, status=prob.status, u=u.value.copy(), v=v.value.copy(), r=r.value.copy(),
               z=z.value.copy(), C=C.value.copy(), L=L.value.copy(), F=F.value.copy(),
               Kin=np.array([K1] + list(K.value[:-1])), E=E,
               Lam=dual(goods), gam=dual(teach), a=dual(trans), eta=dual(acc),
               o=dual(op), b=dual(cap),
               psi=dual(irr) if irr else np.zeros(T - 1))
    out["q"] = out["u"] + out["v"]
    out["Lam_formula"] = np.array([e.beta ** t * N[t] / out["C"][t] for t in range(T)])
    out["FL"] = e.k * (out["L"] / out["Kin"]) ** (e.alpha - 1)
    out["h"] = out["o"] - out["b"] - out["Lam"] * (e.g + e.tau * out["FL"])
    if e.quality:
        out["zu"], out["zv"], out["o_v"] = out["z"], zv.value.copy(), dual(opv)
        out["z"] = out["zu"] + out["zv"]
        sh = (e.p * out["zu"] + pR * out["zv"]) / (e.p * out["zu"] + pR * out["zv"] + out["F"])
    else:
        sh = e.p * out["z"] / (e.p * out["z"] + out["F"])
    out["share"] = float(np.mean(sh))
    out["share6"] = float(np.mean(sh[:6]))
    out["disc"] = float(_discounts(e.beta, N).sum())
    return out


def ce_gain(Wa: float, W0: float, disc: float) -> float:
    return 100 * (np.exp((Wa - W0) / disc) - 1)


def ce_loss(W1: float, W: float, disc: float) -> float:
    return 100 * (1 - np.exp(-(W1 - W) / disc))


def cutoff_formula(e: OneClass, s0: dict) -> tuple[float, np.ndarray]:
    T = e.T
    terms = np.array([(np.maximum(-s0["h"][s:], 0).sum() + e.theta * s0["gam"][s:].sum()
                       - e.theta_R * s0["gam"][s]) / s0["Lam"][s] for s in range(T)])
    return max(0.0, float(terms.max())), terms


def cutoff_bisect(e: OneClass, hi: float = 3.0, tol: float = 1e-5, rec_tol: float = 1e-5) -> float:
    has = lambda c: solve_one(replace(e, c=c))["r"].sum() > rec_tol
    if not has(0.0):
        return 0.0
    while has(hi):
        hi *= 2
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if has(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def cutoff_bisect_gain(e: OneClass, hi: float = 3.0, tol: float = 1e-5, rec_tol: float = 1e-5,
                       gain_tol: float = 1e-7, scs: bool = False) -> float:
    W0 = solve_one(e, records=False, scs=scs)["W"]

    def has(c):
        s = solve_one(replace(e, c=c), scs=scs)
        return bool((np.asarray(s["r"])[:-1] > rec_tol).any()) and s["W"] - W0 > gain_tol
    if not has(0.0):
        return 0.0
    while has(hi):
        hi *= 2
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if has(mid) else (lo, mid)
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class TwoClass:
    N: tuple
    margin: float = 1.05
    lA: float = 0.5
    lB: float = 0.3
    pA: float = 1.0
    tau: float = 0.1
    g: float = 0.05
    H: float = 1.0
    k: float = 1.0
    alpha: float = 0.6
    beta: float = 0.97 ** 15
    zeta: float = 1 - 0.94 ** 15
    zeta_K1: float | None = None
    N0: float = 2.0
    c: float = 0.0
    terminal: str = "abandon"

    def steady(self):
        zk = self.zeta if self.zeta_K1 is None else self.zeta_K1
        FK = 1 / self.beta - 1 + zk
        KL = ((1 - self.alpha) * self.k / (self.alpha * FK)) ** (1 / self.alpha)
        K1 = KL * self.N0 * (self.H - self.tau - self.lA)
        omega = self.k * KL ** (1 - self.alpha)
        pB = self.pA - self.margin * (self.lA - self.lB) * omega
        return K1, pB


def solve_two(e: TwoClass, records: bool = True) -> dict:
    T, N = len(e.N), np.asarray(e.N, float)
    K1, pB = e.steady()
    p, l = [e.pA, pB], [e.lA, e.lB]
    u = cp.Variable((2, T), nonneg=True); v = cp.Variable((2, T), nonneg=True)
    r = cp.Variable((2, T), nonneg=True); z = cp.Variable((2, T), nonneg=True)
    C = cp.Variable(T, pos=True); K = cp.Variable(T, nonneg=True)
    L = cp.Variable(T, nonneg=True); F = cp.Variable(T)
    Kin = [K1] + [K[t - 1] for t in range(1, T)]
    cons = []
    for t in range(T):
        for i in range(2):
            U = 1.0 if t == 0 else u[i, t - 1]
            R = 0 if t == 0 else cp.sum(r[i, :t])
            cons += [u[i, t] + r[i, t] <= U, v[i, t] <= R + r[i, t], z[i, t] <= u[i, t] + v[i, t]]
        q = cp.sum(u[:, t] + v[:, t])
        cons += [q <= N[t], L[t] == e.H * N[t] - e.tau * q - l[0] * z[0, t] - l[1] * z[1, t],
                 F[t] <= (e.k / e.alpha) * cp.geo_mean(cp.hstack([L[t], Kin[t]]), [e.alpha, 1 - e.alpha])]
        Y = p[0] * z[0, t] + p[1] * z[1, t] + F[t]
        if t < T - 1:
            inv = K[t] - (1 - e.zeta) * Kin[t]
            cons += [C[t] + inv + e.g * q + e.c * cp.sum(r[:, t]) <= Y, inv >= 0]
        else:
            salvage = (1 - e.zeta) * Kin[t] if e.terminal == "liquidate" else 0
            cons += [C[t] + e.g * q + e.c * cp.sum(r[:, t]) <= Y + salvage, K[t] == 0]
    if not records:
        cons += [r == 0, v == 0]
    obj = sum(e.beta ** t * N[t] * cp.log(C[t] / N[t]) for t in range(T))
    prob = cp.Problem(cp.Maximize(obj), cons)
    _solve(prob)
    zv, Fv = z.value, F.value
    spec = (p[0] * zv[0] + p[1] * zv[1]) / (p[0] * zv[0] + p[1] * zv[1] + Fv)
    return dict(W=prob.value, r=r.value.copy(), share=float(spec.mean()),
                disc=float(_discounts(e.beta, N).sum()))
