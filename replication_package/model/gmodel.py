"""The planner of the general model: a convex program over skills held in people, handoffs, records and capital, with
the stock-flow law of motion (WWT_LAW) and the rules by which positions close (WWT_CLOSURE). Solved with CLARABEL,
re-solved with SCS, with certified bounds; the cutoff of a record is the multiplier linear program at the optimum.
"""
from __future__ import annotations

import os

import numpy as np
import cvxpy as cp
from scipy import sparse as sp
from scipy.linalg import toeplitz
from scipy.optimize import linprog

LP = dict(method="highs", options=dict(primal_feasibility_tolerance=1e-10,
                                      dual_feasibility_tolerance=1e-10))
ANNUAL_TOL = dict(tol_gap_abs=2e-12, tol_feas=2e-12, tol_gap_rel=2e-12, max_iter=500)
RELAY_TOL = dict(tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, tol_ktratio=1e-10, max_iter=500)
SCS_TOL = dict(eps_abs=1e-10, eps_rel=1e-10, max_iters=2_000_000)
ACCESS = ("pool", "previous_cohort")
LAWS = ("capacity", "stockflow")
SUCCESSOR = ("handoff", "position")
DEFAULT_LAW = os.environ.get("WWT_LAW", "stockflow")
assert DEFAULT_LAW in LAWS, f"WWT_LAW={DEFAULT_LAW!r}: must be one of {LAWS}"
CLOSURES = ("random", "chosen")
CLOSURE_SWITCHES = ("random", "chosen", "chosen_noreserve", "chosen_net", "chosen_idle",
                    "random_noreserve")
ENV_CLOSURE = os.environ.get("WWT_CLOSURE", "chosen_noreserve")
assert ENV_CLOSURE in CLOSURE_SWITCHES, f"WWT_CLOSURE={ENV_CLOSURE!r}: must be one of {CLOSURE_SWITCHES}"
DEFAULT_CLOSURE = "random" if ENV_CLOSURE in ("random", "random_noreserve") else "chosen"
DEFAULT_RESERVE = ENV_CLOSURE not in ("chosen_noreserve", "chosen_idle")
DEFAULT_RESERVE_RANDOM = ENV_CLOSURE != "random_noreserve"
DEFAULT_IDLE = ENV_CLOSURE == "chosen_idle"
LP_RETRIES = [0]
CUTOFF_RELAXED = [0]
CUTOFF_NO_PRIMAL = [0]


def _violation(constraints):
    worst = 0.0
    for con in constraints:
        try:
            v = con.violation()
        except Exception:
            continue
        if v is not None:
            worst = max(worst, float(np.max(np.atleast_1d(v))))
    return worst


def survival_matrix(x):
    cum = np.r_[1.0, np.cumprod(x[:-1])]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        S = np.tril(cum[:, None] / cum[None, :])
    small = cum < 1e-290
    if small.any() or not np.all(np.isfinite(S)):
        lc = np.r_[0.0, np.cumsum(np.log(np.maximum(x[:-1], 1e-300)))]
        L = np.tril(np.exp(np.minimum(lc[:, None] - lc[None, :], 0.0)))
        S = np.where(np.broadcast_to(small[None, :], S.shape) | ~np.isfinite(S), L, S)
    return S, cum


def _linprog(*args, **kw):
    res = linprog(*args, **kw, **LP)
    if res.status != 0:
        LP_RETRIES[0] += 1
        for method, extra in (("highs", dict(presolve=False)), ("highs-ds", {}), ("highs-ipm", {})):
            res = linprog(*args, **kw, method=method, options=dict(LP["options"], **extra))
            if res.status == 0:
                break
    return res


class Planner:
    def __init__(self, W, E, K0, m, *, a, beta, cover=None, lam=1.0, dK=0.0, dH=0.0, dR=0.0, b=0.0,
                 nu=None, U0=None, R0=0.0, partial_access="pool", s=1.0, kd=None, weights=None,
                 p=1.0, tau=0.1, g=0.05, ell=0.5, k=0.0, xibar=0.0, alpha=0.6, extra=None,
                 mu_report=None, tol=None, law=None, Q=None, successor=None, close_records=None, buy=None,
                 closure=None, reserve=None, idle=None, rcap=None):
        W = np.asarray(W, float)
        self.t = t = len(W)
        self.W, self.E = W, np.broadcast_to(np.asarray(E, float), (t,)).copy()
        self.m = np.broadcast_to(np.asarray(m, float), (t,)).copy()
        self.mu = self.m if mu_report is None else np.asarray(mu_report, float)
        self.K0, self.a, self.lam, self.phi = float(K0), float(a), float(lam), 1.0 - float(lam)
        self.dK, self.dH, self.dR, self.b = float(dK), float(dH), float(dR), float(b)
        self.sH = (1 - self.dK) * (1 - self.dH)
        self.sR = (1 - self.dK) * (1 - self.dR)
        self.back = self.b * self.sH * self.dR
        assert partial_access in ACCESS, partial_access
        self.access = partial_access
        self.s, self.beta = float(s), float(beta)
        self.kd = self.beta if kd is None else float(kd)
        self.p, self.tau, self.g, self.ell, self.alpha = float(p), float(tau), float(g), float(ell), float(alpha)
        self.k = np.broadcast_to(np.asarray(k, float), (t,)).copy()
        self.xibar = float(xibar)
        self.extra = np.zeros(t) if extra is None else np.asarray(extra, float)
        assert self.extra.shape == (t,)
        assert 0 <= self.lam <= 1 and 0 <= self.b <= 1 and self.a > 0 and np.all(self.m >= 0)
        assert min(self.dK, self.dH, self.dR) >= 0 and max(self.dK, self.dH, self.dR) <= 1
        self.cover = W.copy() if cover is None else np.asarray(cover, float)
        self.nu = np.zeros(t) if nu is None else np.asarray(nu, float)
        self.U0 = float(self.cover[0] if U0 is None else U0)
        self.R0 = float(R0)
        self.weight = self.s * W * self.beta ** np.arange(t) if weights is None else np.asarray(weights, float)
        self.tol = ANNUAL_TOL if tol is None else tol
        self.law = DEFAULT_LAW if law is None else str(law)
        assert self.law in LAWS, self.law
        self._law_setup(Q, successor, close_records, buy, closure, reserve, idle)
        self.rcap = None if rcap is None else np.broadcast_to(np.asarray(rcap, float), (t,)).copy()
        assert self.rcap is None or (np.all(self.rcap >= 0) and self.law == "stockflow"), "the cap on recording: stock-flow law"
        self._matrix()
        self._caps()
        self.Kmax = [self.K0]
        for w in W[:-1]:
            kk = self.Kmax[-1]
            self.Kmax.append(self.kd * kk + self.s * (self.p * w + w ** alpha * kk ** (1 - alpha) / alpha))
        self.kmat = toeplitz(self.kd ** np.arange(t - 1), np.eye(t - 1)[0])
        self.kinit = self.K0 * self.kd ** np.arange(1, t)
        self.kbudget = np.array(self.Kmax[1:]) - self.kinit

    def _law_setup(self, Q, successor, close_records, buy, closure=None, reserve=None, idle=None):
        t = self.t
        self.Q = None if Q is None else np.asarray(Q, float).copy()
        if self.law == "capacity":
            assert buy is None and successor in (None, "position") and close_records in (None, False), \
                "successor, close_records and buy belong to the stock-flow law"
            assert closure in (None, "random") and reserve in (None, True), "chosen closure belongs to the stock-flow law"
            assert idle in (None, False), "idle records belong to the stock-flow law"
            self.successor, self.close_records, self.buy = "position", False, None
            self.closure, self.reserve, self.idle = "random", True, False
            self.cont = self.cont_R = np.ones(t)
            self.nb, self.nrb = 3, 4
            return
        self.successor = "handoff" if successor is None else str(successor)
        assert self.successor in SUCCESSOR, self.successor
        self.closure = DEFAULT_CLOSURE if closure is None else str(closure)
        assert self.closure in CLOSURES, self.closure
        self.reserve = (DEFAULT_RESERVE if self.closure == "chosen" else DEFAULT_RESERVE_RANDOM) if reserve is None else bool(reserve)
        assert self.reserve or self.access == "pool", "records always in use replace the access rows of the pool"
        self.idle = ((DEFAULT_IDLE if (self.closure == "chosen" and not self.reserve) else False) if idle is None else bool(idle))
        assert not self.idle or (self.closure == "chosen" and not self.reserve and self.access == "pool" and buy is None), \
            "idle records: chosen closure without a free reserve, pool access, no purchased hours"
        assert not (self.closure == "chosen" and close_records is False), "close_records belongs to random closure"
        self.close_records = True if close_records is None else bool(close_records)
        cont = np.ones(t)
        if self.Q is not None:
            assert self.Q.shape == (t,) and np.all(self.Q > 0)
            if self.closure == "random":
                cont[:-1] = np.minimum(1.0, self.Q[1:] / self.Q[:-1])
        self.cont = cont
        self.cont_R = cont if self.close_records else np.ones(t)
        self.buy = None if buy is None else np.broadcast_to(np.asarray(buy, float), (t,)).copy()
        if self.buy is not None:
            assert np.all(self.buy >= self.k - 1e-15), "a purchased lesson takes at least the labour that every lesson used displaces"
        self.nb = (5 if self.buy is not None else 4) + (1 if self.idle else 0)
        self.nrb = 5 if self.reserve else 6

    def _matrix(self):
        t = self.t
        eye, lag, zero = sp.eye(t), sp.eye(t, k=-1), sp.csr_matrix((t, t))
        if self.law == "capacity":
            people = [eye - self.sH * lag, eye, -self.back * lag]
            if self.access == "pool":
                survival = sp.csr_matrix(toeplitz(self.sR ** np.arange(t), np.eye(t)[0]))
                access = [zero, -survival, eye]
                access_rhs = self.R0 * self.sR ** np.arange(t)
            else:
                access = [zero, -eye, eye - self.sR * lag]
                access_rhs = np.r_[self.R0, np.zeros(t - 1)]
            mentor = [sp.diags(self.m), self.a * eye, self.phi * sp.diags(self.m)]
            self.B = sp.bmat([people, access, [eye, zero, eye], mentor], format="csr")
            self.b_rhs = np.r_[self.U0, self.nu[:-1], access_rhs, self.cover, self.E]
            self.Use = self.B[-t:]
            self.Hand = sp.hstack([sp.diags(self.m), zero, sp.diags(self.m)], format="csr")
            self.rows = dict(people=slice(0, t), access=slice(t, 2 * t), positions=slice(2 * t, 3 * t),
                             mentor=slice(3 * t, 4 * t))
            return
        m = self.m
        Dm, D1m = sp.diags(m), sp.diags(1 - m)
        L = sp.diags(self.cont[:-1], -1, shape=(t, t), format="csr")
        Uu, Uv = self.sH * L, self.back * L
        Urhs = np.r_[self.U0, self.cont[:-1] * self.nu[:-1]]
        if self.idle:
            return self._matrix_idle(Dm, D1m, Uu, Uv, Urhs)
        keep = [eye - D1m @ Uu, D1m, -(D1m @ Uv), -eye]
        teach = [-(Dm @ Uu), Dm, -(Dm @ Uv), eye]
        x = self.cont_R * self.sR
        if not self.reserve:
            access = [zero, -eye, eye - sp.diags(x[:-1], -1, shape=(t, t)), zero]
            access_rhs = np.r_[self.R0, np.zeros(t - 1)]
        elif self.access == "pool":
            surv, cum = survival_matrix(x)
            access = [zero, -sp.csr_matrix(surv), eye, zero]
            access_rhs = self.R0 * cum
        else:
            access = [zero, -eye, eye - sp.diags(x[:-1], -1, shape=(t, t)), zero]
            access_rhs = np.r_[self.R0, np.zeros(t - 1)]
        positions = [eye, zero, eye, zero]
        mentor = [zero, self.a * eye, self.phi * Dm, eye]
        use = [zero, self.a * eye, self.phi * Dm, eye]
        hand = [zero, zero, Dm, eye] if self.successor == "handoff" else [Dm, zero, Dm, zero]
        blocks = [keep, teach, access, positions, mentor]
        if not self.reserve:
            blocks.append([zero, eye, -eye, zero])
        if self.buy is not None:
            for row in blocks:
                row.append(zero)
            mentor[-1] = -eye
            use.append(zero)
            hand.append(zero)
        self.B = sp.bmat(blocks, format="csr")
        self.b_rhs = np.r_[(1 - m) * Urhs, m * Urhs, access_rhs, self.cover, self.E]
        if not self.reserve:
            self.b_rhs = np.r_[self.b_rhs, np.zeros(t)]
        self.Use = sp.hstack(use, format="csr")
        self.Hand = sp.hstack(hand, format="csr")
        self.rows = dict(keep=slice(0, t), teach=slice(t, 2 * t), access=slice(2 * t, 3 * t),
                         positions=slice(3 * t, 4 * t), mentor=slice(4 * t, 5 * t))
        if not self.reserve:
            self.rows["inuse"] = slice(5 * t, 6 * t)

    def _matrix_idle(self, Dm, D1m, Uu, Uv, Urhs):
        t = self.t
        eye, zero = sp.eye(t, format="csr"), sp.csr_matrix((t, t))
        x = self.cont_R * self.sR
        Lx = sp.diags(x[:-1], -1, shape=(t, t), format="csr")
        keep = [eye - D1m @ Uu, D1m, -(D1m @ Uv), -eye, zero]
        teach = [-(Dm @ Uu), Dm, -(Dm @ Uv), eye, zero]
        access = [zero, -eye, eye, zero, -eye]
        positions = [eye, eye, zero, zero, eye]
        mentor = [zero, self.a * eye, self.phi * Dm, eye, zero]
        carry = [zero, -Lx, zero, zero, eye - Lx]
        self.B = sp.bmat([keep, teach, access, positions, mentor, carry], format="csr")
        self.b_rhs = np.r_[(1 - self.m) * Urhs, self.m * Urhs, np.zeros(t), self.cover, self.E, np.r_[self.R0, np.zeros(t - 1)]]
        self.Use = sp.hstack([zero, self.a * eye, self.phi * Dm, eye, zero], format="csr")
        self.Hand = sp.hstack([zero, zero, Dm, eye, zero] if self.successor == "handoff" else [Dm, zero, Dm, zero, zero], format="csr")
        self.rows = dict(keep=slice(0, t), teach=slice(t, 2 * t), access=slice(2 * t, 3 * t),
                         positions=slice(3 * t, 4 * t), mentor=slice(4 * t, 5 * t), carry=slice(5 * t, 6 * t))

    def _caps(self):
        t = self.t
        ucap = [self.U0]
        if self.law == "capacity":
            for j in range(t - 1):
                ucap.append(self.sH * ucap[-1] + self.back * self.cover[j] + self.nu[j])
            self.ucap = np.array(ucap)
            self.cap = np.r_[self.cover, self.ucap, self.cover]
            return
        for j in range(t - 1):
            ucap.append(self.cont[j] * (self.sH * ucap[-1] + self.back * self.cover[j] + self.nu[j]))
        self.ucap = np.array(ucap)
        caps = [self.cover, self.ucap, self.cover, self.m * self.ucap]
        if self.buy is not None:
            caps.append(self.m * self.cover + self.a * self.ucap + self.phi * self.m * self.cover)
        if getattr(self, "idle", False):
            caps.append(self.cover.copy())
        if getattr(self, "rcap", None) is not None:
            caps[1] = np.minimum(caps[1], self.rcap)
        self.cap = np.concatenate(caps)

    def blocks(self, x):
        names = ("u", "r", "v", "y", "R") if getattr(self, "idle", False) else ("u", "r", "v", "y", "e")[:self.nb]
        x = np.asarray(x, float)
        return {n: x[i * self.t:(i + 1) * self.t] for i, n in enumerate(names)}

    def bounds(self, mode):
        t = self.t
        lo, hi = np.zeros(self.nb * t), self.cap.copy()
        if isinstance(mode, str):
            if mode == "none":
                hi[t:2 * t] = 0
            else:
                assert mode == "free", mode
        else:
            rf = np.asarray(mode, float)
            lo[t:2 * t] = hi[t:2 * t] = rf
        return lo, hi

    def tangent(self, gradient, mode="free"):
        lo, hi = self.bounds(mode)
        lp = _linprog(-gradient, A_ub=self.B, b_ub=self.b_rhs, bounds=list(zip(lo, np.where(np.isfinite(hi), hi, None))))
        assert lp.success, lp.message
        dual = np.maximum(0, -lp.ineqlin.marginals)
        red = gradient - self.B.T @ dual
        upper = dual @ self.b_rhs + np.maximum(red * lo, red * hi).sum()
        return lp, upper

    def solve(self, c, new_records, supply_bill=None, fix_r=None, solver="CLARABEL"):
        if self.law == "stockflow":
            return self._solve_stockflow(c, new_records, supply_bill, fix_r, solver)
        W, E, m, s, beta, t = self.W, self.E, self.m, self.s, self.beta, self.t
        p, tau, g, ell, al, kd = self.p, self.tau, self.g, self.ell, self.alpha, self.kd
        x = cp.Variable(3 * t, nonneg=True)
        z = cp.Variable(t, nonneg=True)
        kv = cp.Variable(t - 1, nonneg=True)
        K = cp.hstack([self.K0, kv])
        inv = cp.hstack([kv - kd * K[:-1], 0])
        C = cp.Variable(t, pos=True)
        F = cp.Variable(t)
        q = x[:t] + x[2 * t:]
        mentor_rows = self.B[-t:]
        lab = W - cp.multiply(tau * m / s, q) - ell * z
        if np.any(self.k):
            lab = lab - cp.multiply(self.k, mentor_rows @ x)
        cap = self.B @ x <= self.b_rhs
        bill = self.extra.copy()
        if supply_bill is not None:
            bill = bill + np.asarray(supply_bill, float)
            assert np.shape(supply_bill) == (t,) and np.all(np.asarray(supply_bill) >= 0)
        resources = s * (p * z + F / al) - inv - cp.multiply(g * m, q) - c * x[t:2 * t] - bill
        if self.xibar:
            resources = resources - self.xibar * (mentor_rows @ x)
        cons = [cap, z <= q, inv[:-1] >= 0, lab >= 0, cp.PowCone3D(lab, K, F, al), C <= resources]
        if fix_r is not None:
            rf = np.maximum(np.asarray(fix_r, float), 0) * (1 - 1e-7)
            cons.append(x[t:2 * t] == rf)
        elif not new_records:
            cons.append(x[t:2 * t] == 0)
        problem = cp.Problem(cp.Maximize(self.weight @ cp.log(C / (s * W))), cons)
        if solver == "CLARABEL":
            problem.solve(solver="CLARABEL", canon_backend=cp.SCIPY_CANON_BACKEND, **self.tol)
        else:
            assert solver == "SCS", solver
            problem.solve(solver="SCS", canon_backend=cp.SCIPY_CANON_BACKEND, **SCS_TOL)
        assert problem.status in ("optimal", "optimal_inaccurate"), problem.status
        stats = problem.solver_stats
        raw_violation = _violation(problem.constraints)
        raw = np.maximum(x.value, 0).reshape(3, t).copy()
        u, r, v = np.maximum(x.value, 0).reshape(3, t)
        if fix_r is None and not new_records:
            r[:] = 0
        U = np.zeros(t + 1)
        R = np.zeros(t + 1)
        U[0], R[0] = self.U0, self.R0
        a, phi = self.a, self.phi
        for j in range(t):
            u[j] = min(u[j], U[j], E[j] / m[j] if m[j] > 0 else np.inf, self.cover[j])
            r[j] = min(r[j], U[j] - u[j], max(0, E[j] - m[j] * u[j]) / a)
            if self.access == "pool":
                acc = R[j] + r[j]
            else:
                acc = (self.R0 if j == 0 else self.sR * v[j - 1]) + r[j]
            v[j] = min(v[j], acc, self.cover[j] - u[j])
            if phi * m[j] > 0:
                v[j] = min(v[j], max(0, E[j] - m[j] * u[j] - a * r[j]) / (phi * m[j]))
            v[j] = max(v[j], 0.0)
            U[j + 1] = self.sH * u[j] + self.back * v[j] + self.nu[j]
            R[j + 1] = self.sR * (R[j] + r[j])
        q = u + v
        K = np.r_[self.K0, kv.value]
        for j in range(1, t):
            K[j] = max(K[j], kd * K[j - 1])
        used = m * u + a * r + phi * m * v
        before_z = W - tau * m / s * q - self.k * used
        assert min(before_z) > 0
        z = np.clip((before_z - K * (ell / p) ** (1 / (1 - al))) / ell, 0, q) if p > 0 else np.zeros(t)
        lab = before_z - ell * z
        Fv = lab ** al * K ** (1 - al) / al
        output = s * (p * z + Fv)
        Cv = output - np.r_[K[1:] - kd * K[:-1], 0] - g * m * q - c * r - self.xibar * used - bill
        assert min(Cv) > 0 and min(lab) > 0
        value = self.weight @ np.log(Cv / (s * W))
        lam = self.weight / Cv
        wage = (K / lab) ** (1 - al)
        h, grad0, zp = self.gradients(lam, wage)
        grad = grad0 - np.r_[np.zeros(t), c * lam, np.zeros(t)]
        mode = (r if fix_r is not None else "free") if (new_records or fix_r is not None) else "none"
        _, skill_upper = self.tangent(grad, mode)
        FK = (1 - al) * Fv[1:] / K[1:]
        kg = lam[1:] * (s * FK + np.r_[np.full(t - 2, kd), 0]) - lam[:-1]
        returns = kg @ self.kmat
        klp = _linprog(-returns, A_ub=self.kmat, b_ub=self.kbudget)
        assert klp.success
        kdual = np.maximum(0, -klp.ineqlin.marginals)
        kupper = kdual @ self.kbudget + np.maximum(returns - kdual @ self.kmat, 0) @ self.kbudget
        gap = skill_upper - grad @ np.r_[u, r, v] + kupper + kg @ (self.kinit - K[1:]) + np.maximum(zp, 0) @ q - zp @ z
        balance = max(np.max(np.abs(U[1:] - (self.sH * u + self.back * v + self.nu))),
                      np.max(np.abs(R[1:] - self.sR * (R[:-1] + r))))
        residual = max(0, max(self.B @ np.r_[u, r, v] - self.b_rhs))
        assert balance < 1e-9 and residual < 1e-9, (balance, residual)
        assert max(U[:-1] - self.ucap) < 1e-9
        trace = dict(W=W, Qbar=self.cover, E=E, mu=self.mu, resource_handoffs=m, capacity_used=used, L=lab,
                     output=output, welfare_weight=self.weight, F_L=wage, ordinary_output=s * Fv,
                     net_position_margin=s * (p - ell * wage), learner_goods=g * m * q,
                     supply_bill=bill, handoff_mastery=m * q, record_goods=c * r,
                     rent=cap.dual_value[-t:] / lam, available=U[:-1] + R[:-1], U=U[:-1], R=R[:-1],
                     u=u, r=r, v=v, q=q, z=z, K=K, C=Cv, F=Fv, discarded=U[:-1] - u - r,
                     renewal_next=self.nu, dormant=R[:-1] + r - v, slack=E - used,
                     y=m * u, e=np.zeros(t), untaught=np.zeros(t))
        return dict(lo=value, hi=value + max(0, gap) + 1e-11, obj=problem.value, h=h, grad0=grad0, lam=lam,
                    trace=trace, raw=dict(u=raw[0], r=raw[1], v=raw[2]), balance=balance, residual=residual,
                    status=problem.status, solver=solver, iters=stats.num_iters, solve_time=stats.solve_time,
                    raw_violation=raw_violation, cap_duals=np.asarray(cap.dual_value, float).copy())

    def _solve_stockflow(self, c, new_records, supply_bill, fix_r, solver):
        W, E, m, s, t, nb = self.W, self.E, self.m, self.s, self.t, self.nb
        p, tau, g, ell, al, kd = self.p, self.tau, self.g, self.ell, self.alpha, self.kd
        x = cp.Variable(nb * t, nonneg=True)
        z = cp.Variable(t, nonneg=True)
        kv = cp.Variable(t - 1, nonneg=True)
        K = cp.hstack([self.K0, kv])
        inv = cp.hstack([kv - kd * K[:-1], 0])
        C = cp.Variable(t, pos=True)
        F = cp.Variable(t)
        q = x[:t] + x[2 * t:3 * t]
        used = self.Use @ x
        hand = self.Hand @ x
        extra_lab = None if self.buy is None else self.buy - self.k
        lab = W - (tau / s) * hand - ell * z
        if np.any(self.k):
            lab = lab - cp.multiply(self.k, used)
        if extra_lab is not None:
            lab = lab - cp.multiply(extra_lab, x[4 * t:5 * t])
        cap = self.B @ x <= self.b_rhs
        bill = self.extra.copy()
        if supply_bill is not None:
            bill = bill + np.asarray(supply_bill, float)
            assert np.shape(supply_bill) == (t,) and np.all(np.asarray(supply_bill) >= 0)
        resources = s * (p * z + F / al) - inv - g * hand - c * x[t:2 * t] - bill
        if self.xibar:
            resources = resources - self.xibar * used
        cons = [cap, z <= q, inv[:-1] >= 0, lab >= 0, cp.PowCone3D(lab, K, F, al), C <= resources]
        if fix_r is not None:
            rf = np.maximum(np.asarray(fix_r, float), 0) * (1 - 1e-7)
            if self.rcap is not None:
                rf = np.minimum(rf, self.rcap)
            cons.append(x[t:2 * t] == rf)
        elif not new_records:
            cons.append(x[t:2 * t] == 0)
        elif self.rcap is not None:
            cons.append(x[t:2 * t] <= self.rcap)
        problem = cp.Problem(cp.Maximize(self.weight @ cp.log(C / (s * W))), cons)
        if solver == "CLARABEL":
            problem.solve(solver="CLARABEL", canon_backend=cp.SCIPY_CANON_BACKEND, **self.tol)
        else:
            assert solver == "SCS", solver
            problem.solve(solver="SCS", canon_backend=cp.SCIPY_CANON_BACKEND, **SCS_TOL)
        assert problem.status in ("optimal", "optimal_inaccurate"), problem.status
        stats = problem.solver_stats
        raw_violation = _violation(problem.constraints)
        raw = np.maximum(x.value, 0).reshape(nb, t).copy()
        u, r, v, y = (raw[i].copy() for i in range(4))
        e = raw[4].copy() if self.buy is not None else np.zeros(t)
        Rc = raw[nb - 1].copy() if self.idle else None
        if fix_r is None and not new_records:
            r[:] = 0
            if self.idle:
                Rc[:] = 0
        if self.rcap is not None:
            r[:] = np.minimum(r, self.rcap)
        U, R = np.zeros(t + 1), np.zeros(t + 1)
        U[0], R[0] = self.U0, self.R0
        a, phi = self.a, self.phi
        for j in range(t):
            Ej = E[j] + e[j]
            r[j] = min(r[j], U[j], Ej / a)
            held = U[j] - r[j]
            y[j] = min(y[j], m[j] * held, max(0.0, Ej - a * r[j]))
            u[j] = min(u[j], (1 - m[j]) * held + y[j], self.cover[j])
            y[j] = min(y[j], max(0.0, u[j] - (1 - m[j]) * held))
            if self.idle:
                xs_ = self.cont_R[j - 1] * self.sR if j > 0 else 1.0
                Rc[j] = min(Rc[j], self.R0 if j == 0 else xs_ * (Rc[j - 1] + r[j - 1]))
                if u[j] + r[j] > self.cover[j]:
                    r[j] = max(0.0, self.cover[j] - u[j])
                Rc[j] = max(0.0, min(Rc[j], self.cover[j] - u[j] - r[j]))
                acc = Rc[j] + r[j]
            elif self.access == "pool" and self.reserve:
                acc = R[j] + r[j]
            else:
                acc = (self.R0 if j == 0 else self.cont_R[j - 1] * self.sR * v[j - 1]) + r[j]
            v[j] = min(v[j], acc, self.cover[j] - u[j])
            if phi * m[j] > 0:
                v[j] = min(v[j], max(0.0, Ej - y[j] - a * r[j]) / (phi * m[j]))
            v[j] = max(v[j], 0.0)
            if not self.reserve and not self.idle:
                v[j] = max(v[j], r[j])
            U[j + 1] = self.cont[j] * (self.sH * u[j] + self.back * v[j] + self.nu[j])
            R[j + 1] = self.cont_R[j] * self.sR * (R[j] + r[j])
        if self.idle:
            R[:-1] = Rc
            R[-1] = self.cont_R[-1] * self.sR * (Rc[-1] + r[-1])
        q = u + v
        xs = np.r_[u, r, v, y] if self.buy is None else np.r_[u, r, v, y, e]
        if self.idle:
            xs = np.r_[xs, Rc]
        used_v = np.asarray(self.Use @ xs).ravel()
        hand_v = np.asarray(self.Hand @ xs).ravel()
        K = np.r_[self.K0, kv.value]
        for j in range(1, t):
            K[j] = max(K[j], kd * K[j - 1])
        before_z = W - tau / s * hand_v - self.k * used_v - (0.0 if extra_lab is None else extra_lab * e)
        assert min(before_z) > 0
        z = np.clip((before_z - K * (ell / p) ** (1 / (1 - al))) / ell, 0, q) if p > 0 else np.zeros(t)
        lab = before_z - ell * z
        Fv = lab ** al * K ** (1 - al) / al
        output = s * (p * z + Fv)
        Cv = output - np.r_[K[1:] - kd * K[:-1], 0] - g * hand_v - c * r - self.xibar * used_v - bill
        assert min(Cv) > 0 and min(lab) > 0
        value = self.weight @ np.log(Cv / (s * W))
        lam = self.weight / Cv
        wage = (K / lab) ** (1 - al)
        h, grad0, zp = self.gradients(lam, wage)
        grad = grad0 - np.r_[np.zeros(t), c * lam, np.zeros((nb - 2) * t)]
        mode = (r if fix_r is not None else "free") if (new_records or fix_r is not None) else "none"
        _, skill_upper = self.tangent(grad, mode)
        FK = (1 - al) * Fv[1:] / K[1:]
        kg = lam[1:] * (s * FK + np.r_[np.full(t - 2, kd), 0]) - lam[:-1]
        returns = kg @ self.kmat
        klp = _linprog(-returns, A_ub=self.kmat, b_ub=self.kbudget)
        assert klp.success
        kdual = np.maximum(0, -klp.ineqlin.marginals)
        kupper = kdual @ self.kbudget + np.maximum(returns - kdual @ self.kmat, 0) @ self.kbudget
        gap = skill_upper - grad @ xs + kupper + kg @ (self.kinit - K[1:]) + np.maximum(zp, 0) @ q - zp @ z
        balance = max(np.max(np.abs(U[1:] - self.cont * (self.sH * u + self.back * v + self.nu))),
                      0.0 if self.idle else np.max(np.abs(R[1:] - self.cont_R * self.sR * (R[:-1] + r))))
        residual = max(0, max(self.B @ xs - self.b_rhs))
        if self.rcap is not None:
            residual = max(residual, float(np.max(r - self.rcap)))
        assert balance < 1e-9 and residual < 1e-9, (balance, residual)
        assert max(U[:-1] - self.ucap) < 1e-9
        duals = np.asarray(cap.dual_value, float).copy()
        Rt = R[:-1] if (self.reserve or self.idle) else v - r
        trace = dict(W=W, Qbar=self.cover, E=E, mu=self.mu, resource_handoffs=m, capacity_used=used_v, L=lab,
                     output=output, welfare_weight=self.weight, F_L=wage, ordinary_output=s * Fv,
                     net_position_margin=s * (p - ell * wage), learner_goods=g * hand_v,
                     supply_bill=bill, handoff_mastery=hand_v, record_goods=c * r,
                     rent=duals[self.rows["mentor"]] / lam, available=U[:-1] + Rt, U=U[:-1], R=Rt,
                     u=u, r=r, v=v, q=q, z=z, K=K, C=Cv, F=Fv, discarded=U[:-1] - r - u,
                     renewal_next=self.nu, dormant=Rt + r - v, slack=E + e - used_v,
                     y=y, e=e, untaught=np.maximum(0.0, m * (U[:-1] - r) - y),
                     purchase_labour=np.zeros(t) if extra_lab is None else (extra_lab + self.k) * e,
                     keep_dual=duals[self.rows["keep"]] / lam, teach_dual=duals[self.rows["teach"]] / lam)
        rawd = dict(u=raw[0], r=raw[1], v=raw[2], y=raw[3])
        if self.buy is not None:
            rawd["e"] = raw[4]
        if self.idle:
            rawd["R"] = raw[nb - 1]
        return dict(lo=value, hi=value + max(0, gap) + 1e-11, obj=problem.value, h=h, grad0=grad0, lam=lam,
                    trace=trace, raw=rawd, balance=balance, residual=residual,
                    status=problem.status, solver=solver, iters=stats.num_iters, solve_time=stats.solve_time,
                    raw_violation=raw_violation, cap_duals=duals)

    def successor_cost(self, lam, wage):
        return lam * (self.g + self.tau * wage)

    def gradients(self, lam, wage):
        zp = lam * self.s * (self.p - self.ell * wage)
        if self.law == "capacity":
            h = np.maximum(0, zp) - lam * (self.g + self.tau * wage) * self.m
            price = lam * (self.s * wage * self.k + self.xibar)
            grad0 = np.r_[h - price * self.m, -price * self.a, h - price * self.phi * self.m]
            return h, grad0, zp
        hpos = np.maximum(0, zp)
        succ = self.successor_cost(lam, wage)
        price = lam * (self.s * wage * self.k + self.xibar)
        m = self.m
        if self.successor == "handoff":
            gu, gy = hpos, -succ - price
        else:
            gu, gy = hpos - succ * m, -price
        parts = [gu, -price * self.a, hpos - succ * m - price * self.phi * m, gy]
        if self.buy is not None:
            parts.append(-lam * self.s * wage * (self.buy - self.k))
        if getattr(self, "idle", False):
            parts.append(np.zeros(self.t))
        return hpos, np.concatenate(parts), zp

    def cutoff(self, grad, lam):
        t, nb, nrb = self.t, self.nb, self.nrb
        assert grad.shape == (nb * t,)
        base, _ = self.tangent(grad, "none")
        if np.all(self.E == 0):
            return 0.0, np.nan
        unit = np.r_[np.zeros(t), lam, np.zeros((nb - 2) * t)]
        B = sp.diags(np.tile(lam, nrb)) @ self.B @ sp.diags(1 / np.tile(lam, nb))
        dummy = -unit / np.tile(lam, nb)
        dual_rows = sp.hstack([-B.T, sp.csr_matrix(dummy[:, None])], format="csr")
        prices = grad / np.tile(lam, nb)
        positive = np.flatnonzero(base.x > 1e-10)
        active = self.b_rhs - self.B @ base.x < 1e-9
        dual = _linprog(np.r_[np.zeros(nrb * t), 1], A_ub=dual_rows, b_ub=-prices,
                       A_eq=dual_rows[positive], b_eq=-prices[positive],
                       bounds=[(0, None if flag else 0) for flag in active] + [(0, None)])
        if not dual.success:
            d0 = np.maximum(0, -base.ineqlin.marginals)
            red = grad - self.B.T @ d0
            relax = np.where((base.x <= 1e-10) & (unit == 0) & (red > 0) & (red <= 1e-8), red, 0.0) / np.tile(lam, nb)
            CUTOFF_RELAXED[0] += 1
            print(f"[gmodel.cutoff] multiplier LP solved again with {int(np.sum(relax > 0))} sub-tolerance reduced costs "
                  f"(largest {float(np.max(red * (relax > 0))):.2e})", flush=True)
            dual = _linprog(np.r_[np.zeros(nrb * t), 1], A_ub=dual_rows, b_ub=-prices + relax,
                           A_eq=dual_rows[positive], b_eq=-prices[positive],
                           bounds=[(0, None if flag else 0) for flag in active] + [(0, None)])
        assert dual.success, dual.message
        self.last_cutoff_multipliers = np.asarray(dual.x, float).copy()
        ratio = _linprog(np.r_[-grad, -base.fun], A_ub=sp.hstack([self.B, sp.csr_matrix(-self.b_rhs[:, None])]),
                        b_ub=np.zeros(nrb * t), A_eq=[np.r_[unit, 0]], b_eq=[1])
        if not ratio.success or abs(max(0, -ratio.fun) - dual.fun) >= 5e-7:
            slack = self.b_rhs - self.B @ base.x
            matrix = sp.vstack([self.B, -sp.eye(nb * t)])
            column = np.r_[slack, base.x]
            ratio = _linprog(np.r_[-grad, 0], A_ub=sp.hstack([matrix, -column[:, None]]),
                            b_ub=np.zeros((nrb + nb) * t), A_eq=[np.r_[unit, 0]], b_eq=[1],
                            bounds=[(None, None)] * (nb * t) + [(0, None)])
        if not ratio.success:
            _, v0 = self.tangent(grad, "none")
            ratio = _linprog(np.r_[-grad, max(v0, -base.fun)], A_ub=sp.hstack([self.B, sp.csr_matrix(-self.b_rhs[:, None])]),
                            b_ub=np.zeros(nrb * t), A_eq=[np.r_[unit, 0]], b_eq=[1])
            if not ratio.success:
                CUTOFF_NO_PRIMAL[0] += 1
                print(f"[gmodel.cutoff] no Charnes-Cooper primal; dual value {dual.fun:.8f} reported alone", flush=True)
                return dual.fun, np.nan
        primal = max(0, -ratio.fun)
        assert abs(primal - dual.fun) < 5e-7, (primal, dual.fun)
        return dual.fun, primal

    def upper_gain(self, base, c):
        grad = base["grad0"] - np.r_[np.zeros(self.t), c * base["lam"], np.zeros((self.nb - 2) * self.t)]
        _, upper = self.tangent(grad, "free")
        without, _ = self.tangent(base["grad0"], "none")
        return upper - base["grad0"] @ without.x

    def with_records(self, **changes):
        new = object.__new__(Planner)
        new.__dict__.update(self.__dict__)
        for key, val in changes.items():
            if key == "partial_access":
                assert val in ACCESS
                new.access = val
            elif key == "lam":
                new.lam, new.phi = float(val), 1 - float(val)
            else:
                setattr(new, key, float(val))
        new.sH = (1 - new.dK) * (1 - new.dH)
        new.sR = (1 - new.dK) * (1 - new.dR)
        new.back = new.b * new.sH * new.dR
        new._matrix()
        new._caps()
        return new
