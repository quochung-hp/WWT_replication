"""The extended planner: records that need upkeep or date, several plant types, fixed capacity.
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp
from scipy import sparse as sp
from scipy.linalg import toeplitz
from scipy.optimize import linprog

from gmodel import LP, SCS_TOL, _linprog, _violation, survival_matrix


class XP:
    def __init__(self, base, types=None, upkeep=0.0, upkeep_mode="lapse", trained=False, tq=None, lam=None, a=None):
        for k in ("W", "t", "K0", "beta", "kd", "s", "p", "tau", "g", "ell", "alpha", "k", "xibar", "extra", "weight", "tol",
                  "m", "mu", "dK", "dH", "dR", "b", "sH", "sR", "back", "R0", "Kmax", "kmat", "kinit", "kbudget", "access"):
            setattr(self, k, getattr(base, k))
        self.law = getattr(base, "law", "capacity")
        self.successor = getattr(base, "successor", "position")
        self.cont = getattr(base, "cont", np.ones(base.t))
        self.cont_R = getattr(base, "cont_R", np.ones(base.t))
        assert getattr(base, "buy", None) is None, "purchased hours are solved by gmodel.Planner, not XP"
        self.closure = getattr(base, "closure", "random")
        self.reserve = bool(getattr(base, "reserve", True))
        self.idle = bool(getattr(base, "idle", False))
        assert getattr(base, "rcap", None) is None, "the cap on recording is solved by gmodel.Planner, not XP"
        self.taught = np.asarray(getattr(base, "taught", base.m), float).copy()
        self.sf = self.law == "stockflow"
        self.a = base.a if a is None else float(a)
        self.lam = base.lam if lam is None else float(lam)
        self.phi = 1.0 - self.lam
        t = self.t
        if types is None:
            types = [dict(E=base.E, cover=base.cover, U0=base.U0, nu=base.nu)]
        self.types = [dict(E=np.asarray(x["E"], float).copy(), cover=np.asarray(x["cover"], float).copy(), U0=float(x["U0"]),
                           nu=np.asarray(x.get("nu", np.zeros(t)), float).copy()) for x in types]
        self.J = len(self.types)
        self.upkeep, self.upkeep_mode, self.trained = float(upkeep), upkeep_mode, bool(trained)
        assert upkeep_mode in ("lapse", "mandatory")
        assert not (trained and self.access != "pool") and not (upkeep and (self.dR or self.b))
        assert self.reserve or (self.law == "stockflow" and self.closure in ("chosen", "random") and self.access == "pool"), \
            "records without a reserve: stock-flow law, pool access"
        assert self.reserve or not self.upkeep or upkeep_mode == "lapse", "records always in use with mandatory upkeep are not supported"
        assert not self.idle or (self.sf and not self.reserve and not self.upkeep and self.access == "pool"), \
            "idle records: stock-flow law, chosen closure without a free reserve, pool access, no upkeep"
        self.nb = (4 if self.upkeep else 3) + (1 if self.sf else 0) + (1 if self.idle else 0)
        self.tq = np.zeros(t) if tq is None else np.asarray(tq, float)
        self.tq_hand = np.zeros(t)
        self.cover = np.sum([x["cover"] for x in self.types], axis=0)
        self.E = np.sum([x["E"] for x in self.types], axis=0)
        self.U0 = float(np.sum([x["U0"] for x in self.types]))
        self._matrix()

    def _matrix(self):
        if self.sf:
            return self._matrix_sf()
        t, J, nb = self.t, self.J, self.nb
        eye, lag, zero = sp.eye(t, format="csr"), sp.eye(t, k=-1, format="csr"), sp.csr_matrix((t, t))
        self.row_names = None
        rows_all, rhs_all, use_all, rec_all = [], [], [], []
        for x in self.types:
            cov, E, nu, U0 = x["cover"], x["E"], x["nu"], x["U0"]
            up = self.upkeep
            people = [eye - self.sH * lag, eye, -self.back * lag] + ([zero] if up else [])
            blocks = [people]
            rhs = [np.r_[U0, nu[:-1]]]
            survival = sp.csr_matrix(toeplitz(self.sR ** np.arange(t), np.eye(t)[0]))
            if not up:
                if self.access == "pool":
                    blocks.append([zero, -survival, eye])
                    rhs.append(self.R0 * self.sR ** np.arange(t))
                else:
                    blocks.append([zero, -eye, eye - self.sR * lag])
                    rhs.append(np.r_[self.R0, np.zeros(t - 1)])
            else:
                blocks.append([zero, -eye, eye, -eye])
                rhs.append(np.r_[self.R0 * 0.0, np.zeros(t - 1)])
            blocks.append([eye, zero, eye] + ([zero] if up else []))
            rhs.append(cov)
            men = [sp.diags(self.m), self.a * eye, self.phi * sp.diags(self.m)] + ([self.a * up * eye] if up else [])
            blocks.append(men)
            if self.trained:
                ratio = np.r_[0.0, E[1:] / cov[:-1]]
                tr = sp.diags(ratio) @ lag
                blocks[-1][0] = blocks[-1][0] - tr
                blocks[-1][2] = blocks[-1][2] - tr
                rhs.append(np.r_[E[0] * U0 / cov[0], np.zeros(t - 1)])
            else:
                rhs.append(E)
            if up:
                stock = [zero, -lag, zero, eye - lag]
                rows_stock = [stock]
                rhs_stock = [np.zeros(t)]
                if self.upkeep_mode == "mandatory":
                    rows_stock.append([zero, lag, zero, -(eye - lag)])
                    rhs_stock.append(np.zeros(t))
                blocks = blocks + rows_stock
                rhs = rhs + rhs_stock
            B = sp.bmat(blocks, format="csr")
            rows_all.append(B)
            rhs_all.append(np.concatenate(rhs))
            use_all.append(sp.hstack([sp.diags(self.m), self.a * eye, self.phi * sp.diags(self.m)]
                                     + ([self.a * up * eye] if up else []), format="csr"))
            rec_all.append(sp.hstack([zero, eye, zero] + ([up * eye] if up else []), format="csr"))
        self.B = sp.block_diag(rows_all, format="csr")
        self.b_rhs = np.concatenate(rhs_all)
        self.nrow_block = rows_all[0].shape[0] // t
        self.mentor_block = 3
        self.Use = sp.hstack(use_all, format="csr")
        self.Rg = sp.hstack(rec_all, format="csr")
        Q_cols = []
        for j in range(J):
            block = [eye, zero, eye] + ([zero] if self.upkeep else [])
            Q_cols.append(sp.hstack(block, format="csr"))
        self.Qm = sp.hstack(Q_cols, format="csr")
        self.Hm = sp.diags(self.m) @ self.Qm
        caps = []
        for x in self.types:
            ucap = [x["U0"]]
            for j in range(t - 1):
                ucap.append(self.sH * ucap[-1] + self.back * x["cover"][j] + x["nu"][j])
            ucap = np.array(ucap)
            x["ucap"] = ucap
            s_cap = x["cover"] if self.upkeep_mode == "lapse" else np.cumsum(ucap)
            caps += [x["cover"], ucap, x["cover"]] + ([s_cap] if self.upkeep else [])
        self.cap = np.concatenate(caps)
        n = t * nb
        self.col = [{k: slice(j * n + i * t, j * n + (i + 1) * t) for i, k in enumerate(["u", "r", "v"] + (["s"] if self.upkeep else []))}
                    for j in range(J)]
        self.n = n * J

    def _matrix_sf(self):
        t, J, nb, up = self.t, self.J, self.nb, self.upkeep
        eye, zero = sp.eye(t, format="csr"), sp.csr_matrix((t, t))
        names = ["u", "r", "v"] + (["s"] if up else []) + ["y"] + (["R"] if self.idle else [])
        m = self.m
        Dm, D1m = sp.diags(m), sp.diags(1 - m)
        L = sp.diags(self.cont[:-1], -1, shape=(t, t), format="csr")
        LR = sp.diags(self.cont_R[:-1], -1, shape=(t, t), format="csr")
        x_surv = self.cont_R * self.sR
        surv, cum = survival_matrix(x_surv)
        surv = sp.csr_matrix(surv)

        def row(**cells):
            return [cells.get(k, zero) for k in names]
        rows_all, rhs_all, use_all, rec_all, q_all, h_all = [], [], [], [], [], []
        for x in self.types:
            cov, E, nu, U0 = x["cover"], x["E"], x["nu"], x["U0"]
            Uu, Uv = self.sH * L, self.back * L
            Urhs = np.r_[U0, self.cont[:-1] * nu[:-1]]
            blocks = [row(u=eye - D1m @ Uu, r=D1m, v=-(D1m @ Uv), y=-eye),
                      row(u=-(Dm @ Uu), r=Dm, v=-(Dm @ Uv), y=eye)]
            rhs = [(1 - m) * Urhs, m * Urhs]
            if self.idle:
                blocks.append(row(r=-eye, v=eye, R=-eye))
                rhs.append(np.zeros(t))
            elif not up:
                if not self.reserve:
                    blocks.append(row(r=-eye, v=eye - sp.diags(x_surv[:-1], -1, shape=(t, t))))
                    rhs.append(np.r_[self.R0, np.zeros(t - 1)])
                elif self.access == "pool":
                    blocks.append(row(r=-surv, v=eye))
                    rhs.append(self.R0 * cum)
                else:
                    blocks.append(row(r=-eye, v=eye - sp.diags(x_surv[:-1], -1, shape=(t, t))))
                    rhs.append(np.r_[self.R0, np.zeros(t - 1)])
            else:
                blocks.append(row(r=-eye, v=eye, s=-eye))
                rhs.append(np.zeros(t))
            blocks.append(row(u=eye, r=eye, R=eye) if self.idle else row(u=eye, v=eye))
            rhs.append(cov)
            men = dict(r=self.a * eye, v=self.phi * Dm, y=eye)
            if up:
                men["s"] = self.a * up * eye
            if self.trained:
                ratio = np.r_[0.0, E[1:] / cov[:-1]]
                tr = sp.diags(ratio) @ sp.eye(t, k=-1, format="csr")
                men["u"] = -tr
                men["v"] = men["v"] - tr
                rhs_m = np.r_[E[0] * U0 / cov[0], np.zeros(t - 1)]
            else:
                rhs_m = E
            blocks.append(row(**men))
            rhs.append(rhs_m)
            if self.idle:
                Lx = sp.diags(x_surv[:-1], -1, shape=(t, t), format="csr")
                blocks.append(row(r=-Lx, R=eye - Lx))
                rhs.append(np.r_[self.R0, np.zeros(t - 1)])
            elif not self.reserve:
                blocks.append(row(r=eye, v=-eye))
                rhs.append(np.zeros(t))
            if up and not self.reserve:
                blocks.append(row(v=-LR, s=eye))
                rhs.append(np.zeros(t))
            elif up:
                blocks.append(row(r=-LR, s=eye - LR))
                rhs.append(np.zeros(t))
                if self.upkeep_mode == "mandatory":
                    blocks.append(row(r=LR, s=-(eye - LR)))
                    rhs.append(np.zeros(t))
            rows_all.append(sp.bmat(blocks, format="csr"))
            rhs_all.append(np.concatenate(rhs))
            u_ = dict(r=self.a * eye, v=self.phi * Dm, y=eye)
            if up:
                u_["s"] = self.a * up * eye
            use_all.append(sp.hstack(row(**u_), format="csr"))
            rec_all.append(sp.hstack(row(r=eye, **({"s": up * eye} if up else {})), format="csr"))
            q_all.append(sp.hstack(row(u=eye, v=eye), format="csr"))
            h_all.append(sp.hstack(row(v=Dm, y=eye) if self.successor == "handoff" else row(u=Dm, v=Dm), format="csr"))
        self.B = sp.block_diag(rows_all, format="csr")
        self.b_rhs = np.concatenate(rhs_all)
        self.nrow_block = rows_all[0].shape[0] // t
        self.mentor_block = 4
        self.Use = sp.hstack(use_all, format="csr")
        self.Rg = sp.hstack(rec_all, format="csr")
        self.Qm = sp.hstack(q_all, format="csr")
        self.Hm = sp.hstack(h_all, format="csr")
        caps = []
        for x in self.types:
            ucap = [x["U0"]]
            for j in range(t - 1):
                ucap.append(self.cont[j] * (self.sH * ucap[-1] + self.back * x["cover"][j] + x["nu"][j]))
            ucap = np.array(ucap)
            x["ucap"] = ucap
            s_cap = x["cover"] if self.upkeep_mode == "lapse" else np.cumsum(ucap)
            caps += [x["cover"], ucap, x["cover"]] + ([s_cap] if up else []) + [m * ucap] + ([x["cover"]] if self.idle else [])
        self.cap = np.concatenate(caps)
        n = t * nb
        self.col = [{k: slice(j * n + i * t, j * n + (i + 1) * t) for i, k in enumerate(names)} for j in range(J)]
        self.n = n * J

    def bounds(self, mode):
        lo, hi = np.zeros(self.n), self.cap.copy()
        if isinstance(mode, str):
            if mode == "none":
                for c in self.col:
                    hi[c["r"]] = 0
                    if self.upkeep:
                        hi[c["s"]] = 0
            else:
                assert mode == "free", mode
        else:
            rf = np.asarray(mode, float).reshape(self.J, self.t)
            for j, c in enumerate(self.col):
                lo[c["r"]] = hi[c["r"]] = rf[j]
        return lo, hi

    def tangent(self, gradient, mode="free"):
        lo, hi = self.bounds(mode)
        lp = _linprog(-gradient, A_ub=self.B, b_ub=self.b_rhs, bounds=list(zip(lo, np.where(np.isfinite(hi), hi, None))))
        assert lp.success, lp.message
        dual = np.maximum(0, -lp.ineqlin.marginals)
        red = gradient - self.B.T @ dual
        upper = dual @ self.b_rhs + np.maximum(red * lo, red * hi).sum()
        return lp, upper

    def q_of(self, x):
        return np.asarray(self.Qm @ x).ravel()

    def solve(self, c, new_records, supply_bill=None, fix_r=None, solver="CLARABEL", rebate=None, verbose=False):
        W, m, s, beta, t = self.W, self.m, self.s, self.beta, self.t
        p, tau, g, ell, al, kd = self.p, self.tau, self.g, self.ell, self.alpha, self.kd
        bill = self.extra.copy()
        if supply_bill is not None:
            bill = bill + np.asarray(supply_bill, float)
        if rebate is not None:
            bill = bill - np.asarray(rebate, float)
        x = cp.Variable(self.n, nonneg=True)
        z = cp.Variable(t, nonneg=True)
        kv = cp.Variable(t - 1, nonneg=True)
        K = cp.hstack([self.K0, kv])
        inv = cp.hstack([kv - kd * K[:-1], 0])
        C = cp.Variable(t, pos=True)
        F = cp.Variable(t)
        q = self.Qm @ x
        use = self.Use @ x
        if self.sf:
            hand = self.Hm @ x
            lab = W - (tau / s) * hand - ell * z
        else:
            lab = W - cp.multiply(tau * m / s, q) - ell * z
        if np.any(self.k):
            lab = lab - cp.multiply(self.k, use)
        cap = self.B @ x <= self.b_rhs
        if self.sf:
            resources = s * (p * z + F / al) - inv - g * hand - c * (self.Rg @ x) - cp.multiply(self.tq, q) - cp.multiply(self.tq_hand, hand) - bill
        else:
            resources = s * (p * z + F / al) - inv - cp.multiply(g * m, q) - c * (self.Rg @ x) - cp.multiply(self.tq, q) - bill
        if self.xibar:
            resources = resources - self.xibar * use
        cons = [cap, z <= q, inv[:-1] >= 0, lab >= 0, cp.PowCone3D(lab, K, F, al), C <= resources]
        if fix_r is not None:
            rf = np.maximum(np.asarray(fix_r, float).reshape(self.J, t), 0) * (1 - 1e-7)
            for j, cdict in enumerate(self.col):
                cons.append(x[cdict["r"]] == rf[j])
        elif not new_records:
            for cdict in self.col:
                cons.append(x[cdict["r"]] == 0)
                if self.upkeep:
                    cons.append(x[cdict["s"]] == 0)
        problem = cp.Problem(cp.Maximize(self.weight @ cp.log(C / (s * W))), cons)
        if solver == "CLARABEL":
            problem.solve(solver="CLARABEL", canon_backend=cp.SCIPY_CANON_BACKEND, **self.tol)
        else:
            assert solver == "SCS", solver
            problem.solve(solver="SCS", canon_backend=cp.SCIPY_CANON_BACKEND, **SCS_TOL)
        assert problem.status in ("optimal", "optimal_inaccurate"), problem.status
        stats = problem.solver_stats
        raw_violation = _violation(problem.constraints)
        raw = np.maximum(x.value, 0)
        return self._finish(raw.copy(), kv.value, cap.dual_value, problem, stats, raw_violation, c, new_records, fix_r, bill, solver)

    def _reconstruct(self, raw, fix_r, new_records):
        if self.sf:
            return self._reconstruct_sf(raw, fix_r, new_records)
        t, J, m, a, phi, up = self.t, self.J, self.m, self.a, self.phi, self.upkeep
        out = []
        for j in range(J):
            c, x = self.col[j], self.types[j]
            u, r, v = raw[c["u"]].copy(), raw[c["r"]].copy(), raw[c["v"]].copy()
            sv = raw[c["s"]].copy() if up else None
            if fix_r is None and not new_records:
                r[:] = 0
                if up:
                    sv[:] = 0
            U, R = np.zeros(t + 1), np.zeros(t + 1)
            U[0], R[0] = x["U0"], self.R0
            s_prev, r_prev = 0.0, 0.0
            for i in range(t):
                Ei = x["E"][i]
                if self.trained:
                    Ei = x["E"][i] * ((u[i - 1] + v[i - 1]) / x["cover"][i - 1] if i > 0 else x["U0"] / x["cover"][0])
                if up:
                    si_max = s_prev + r_prev if i > 0 else 0.0
                    sv[i] = min(sv[i], si_max)
                    if self.upkeep_mode == "mandatory":
                        sv[i] = si_max
                    avail0 = max(0.0, Ei - a * up * sv[i])
                    if self.upkeep_mode == "lapse":
                        sv[i] = min(sv[i], Ei / (a * up)) if Ei < a * up * sv[i] else sv[i]
                        avail0 = max(0.0, Ei - a * up * sv[i])
                else:
                    avail0 = Ei
                u[i] = min(u[i], U[i], avail0 / m[i] if m[i] > 0 else np.inf, x["cover"][i])
                r[i] = min(r[i], U[i] - u[i], max(0, avail0 - m[i] * u[i]) / a)
                if up:
                    acc = sv[i] + r[i]
                elif self.access == "pool":
                    acc = R[i] + r[i]
                else:
                    acc = (self.R0 if i == 0 else self.sR * v[i - 1]) + r[i]
                v[i] = min(v[i], acc, x["cover"][i] - u[i])
                if phi * m[i] > 0:
                    v[i] = min(v[i], max(0, avail0 - m[i] * u[i] - a * r[i]) / (phi * m[i]))
                v[i] = max(v[i], 0.0)
                U[i + 1] = self.sH * u[i] + self.back * v[i] + x["nu"][i]
                R[i + 1] = self.sR * (R[i] + r[i])
                if up:
                    s_prev, r_prev = sv[i], r[i]
            out.append(dict(u=u, r=r, v=v, s=sv, U=U, R=R, y=m * u))
        return out

    def _reconstruct_sf(self, raw, fix_r, new_records):
        t, J, m, a, phi, up = self.t, self.J, self.m, self.a, self.phi, self.upkeep
        out = []
        for j in range(J):
            c, x = self.col[j], self.types[j]
            u, r, v, y = raw[c["u"]].copy(), raw[c["r"]].copy(), raw[c["v"]].copy(), raw[c["y"]].copy()
            sv = raw[c["s"]].copy() if up else None
            Rc = raw[c["R"]].copy() if self.idle else None
            if fix_r is None and not new_records:
                r[:] = 0
                if up:
                    sv[:] = 0
                if self.idle:
                    Rc[:] = 0
            U, R = np.zeros(t + 1), np.zeros(t + 1)
            U[0], R[0] = x["U0"], self.R0
            s_prev, r_prev = 0.0, 0.0
            for i in range(t):
                Ei = x["E"][i]
                if self.trained:
                    Ei = x["E"][i] * ((u[i - 1] + v[i - 1]) / x["cover"][i - 1] if i > 0 else x["U0"] / x["cover"][0])
                if up:
                    if self.reserve:
                        si_max = self.cont_R[i - 1] * (s_prev + r_prev) if i > 0 else 0.0
                    else:
                        si_max = self.cont_R[i - 1] * v[i - 1] if i > 0 else 0.0
                    sv[i] = min(sv[i], si_max)
                    if self.upkeep_mode == "mandatory":
                        sv[i] = si_max
                    if self.upkeep_mode == "lapse" and Ei < a * up * sv[i]:
                        sv[i] = Ei / (a * up)
                    avail0 = max(0.0, Ei - a * up * sv[i])
                else:
                    avail0 = Ei
                r[i] = min(r[i], U[i], avail0 / a)
                held = U[i] - r[i]
                y[i] = min(y[i], m[i] * held, max(0.0, avail0 - a * r[i]))
                u[i] = min(u[i], (1 - m[i]) * held + y[i], x["cover"][i])
                y[i] = min(y[i], max(0.0, u[i] - (1 - m[i]) * held))
                if self.idle:
                    Rc[i] = min(Rc[i], self.R0 if i == 0 else self.cont_R[i - 1] * self.sR * (Rc[i - 1] + r[i - 1]))
                    if u[i] + r[i] > x["cover"][i]:
                        r[i] = max(0.0, x["cover"][i] - u[i])
                    Rc[i] = max(0.0, min(Rc[i], x["cover"][i] - u[i] - r[i]))
                    acc = Rc[i] + r[i]
                elif up:
                    acc = sv[i] + r[i]
                elif self.access == "pool" and self.reserve:
                    acc = R[i] + r[i]
                else:
                    acc = (self.R0 if i == 0 else self.cont_R[i - 1] * self.sR * v[i - 1]) + r[i]
                v[i] = min(v[i], acc, x["cover"][i] - u[i])
                if phi * m[i] > 0:
                    v[i] = min(v[i], max(0.0, avail0 - y[i] - a * r[i]) / (phi * m[i]))
                v[i] = max(v[i], 0.0)
                if not self.reserve and not self.idle:
                    v[i] = max(v[i], r[i])
                U[i + 1] = self.cont[i] * (self.sH * u[i] + self.back * v[i] + x["nu"][i])
                R[i + 1] = self.cont_R[i] * self.sR * (R[i] + r[i])
                if up:
                    s_prev, r_prev = sv[i], r[i]
            if self.idle:
                R[:-1] = Rc
                R[-1] = self.cont_R[-1] * self.sR * (Rc[-1] + r[-1])
            out.append(dict(u=u, r=r, v=v, s=sv, U=U, R=R, y=y, Rc=Rc))
        return out

    def _finish(self, raw, kv, duals, problem, stats, raw_violation, c, new_records, fix_r, bill, solver):
        W, m, s, beta, t = self.W, self.m, self.s, self.beta, self.t
        p, tau, g, ell, al, kd = self.p, self.tau, self.g, self.ell, self.alpha, self.kd
        parts = self._reconstruct(raw, fix_r, new_records)
        xs = np.zeros(self.n)
        for j, cdict in enumerate(self.col):
            for nm, y in (("u", parts[j]["u"]), ("r", parts[j]["r"]), ("v", parts[j]["v"])):
                xs[cdict[nm]] = y
            if self.upkeep:
                xs[cdict["s"]] = parts[j]["s"]
            if self.sf:
                xs[cdict["y"]] = parts[j]["y"]
            if self.idle:
                xs[cdict["R"]] = parts[j]["Rc"]
        q = np.asarray(self.Qm @ xs).ravel()
        used = np.asarray(self.Use @ xs).ravel()
        rec_units = np.asarray(self.Rg @ xs).ravel()
        hand = np.asarray(self.Hm @ xs).ravel()
        K = np.r_[self.K0, kv]
        for j in range(1, t):
            K[j] = max(K[j], kd * K[j - 1])
        before_z = (W - tau / s * hand - self.k * used) if self.sf else (W - tau * m / s * q - self.k * used)
        assert min(before_z) > 0
        z = np.clip((before_z - K * (ell / p) ** (1 / (1 - al))) / ell, 0, q) if p > 0 else np.zeros(t)
        lab = before_z - ell * z
        Fv = lab ** al * K ** (1 - al) / al
        output = s * (p * z + Fv)
        if self.sf:
            Cv = output - np.r_[K[1:] - kd * K[:-1], 0] - g * hand - c * rec_units - self.tq * q - self.tq_hand * hand - self.xibar * used - bill
        else:
            Cv = output - np.r_[K[1:] - kd * K[:-1], 0] - g * m * q - c * rec_units - self.tq * q - self.xibar * used - bill
        assert min(Cv) > 0 and min(lab) > 0, (min(Cv), min(lab))
        value = self.weight @ np.log(Cv / (s * W))
        lam = self.weight / Cv
        wage = (K / lab) ** (1 - al)
        h, grad0, zp = self.gradients(lam, wage)
        grad = grad0 - c * (self.Rg.T @ lam)
        mode = (np.concatenate([parts[j]["r"] for j in range(self.J)]) if fix_r is not None else "free") if (new_records or fix_r is not None) else "none"
        _, skill_upper = self.tangent(grad, mode)
        FK = (1 - al) * Fv[1:] / K[1:]
        kg = lam[1:] * (s * FK + np.r_[np.full(t - 2, kd), 0]) - lam[:-1]
        returns = kg @ self.kmat
        klp = _linprog(-returns, A_ub=self.kmat, b_ub=self.kbudget)
        assert klp.success
        kdual = np.maximum(0, -klp.ineqlin.marginals)
        kupper = kdual @ self.kbudget + np.maximum(returns - kdual @ self.kmat, 0) @ self.kbudget
        gap = skill_upper - grad @ xs + kupper + kg @ (self.kinit - K[1:]) + np.maximum(zp, 0) @ q - zp @ z
        resid = max(0.0, float(np.max(self.B @ xs - self.b_rhs)))
        assert resid < 1e-9, resid
        per = []
        for j, x in enumerate(self.types):
            pj = parts[j]
            Rj = pj["R"][:-1] if (self.reserve or self.idle) else pj["v"] - pj["r"]
            per.append(dict(u=pj["u"], r=pj["r"], v=pj["v"], s=pj["s"], y=pj["y"], q=pj["u"] + pj["v"], U=pj["U"][:-1], R=Rj, cover=x["cover"], E=x["E"]))
        u, r, v, yy = (np.sum([p_[k] for p_ in per], axis=0) for k in ("u", "r", "v", "y"))
        U_tot = np.sum([p_["U"] for p_ in per], axis=0)
        R_tot = np.sum([p_["R"] for p_ in per], axis=0)
        trace = dict(W=W, Qbar=self.cover, E=self.E, mu=self.mu, resource_handoffs=m, capacity_used=used, L=lab, output=output,
                     welfare_weight=self.weight, F_L=wage, ordinary_output=s * Fv, net_position_margin=s * (p - ell * wage),
                     learner_goods=g * hand if self.sf else g * m * q, supply_bill=bill, handoff_mastery=hand if self.sf else m * q,
                     record_goods=c * rec_units,
                     U=U_tot, R=R_tot, u=u, r=r, v=v, q=q, z=z, K=K, C=Cv, F=Fv, types=per, y=yy)
        nrow = self.nrow_block * t
        rent = []
        d_all = np.asarray(duals, float)
        for j in range(self.J):
            off = j * nrow + self.mentor_block * t
            rent.append(d_all[off:off + t] / lam)
        trace["rent"] = rent[0] if self.J == 1 else np.array(rent)
        return dict(lo=value, hi=value + max(0, gap) + 1e-11, obj=problem.value, h=h, grad0=grad0, lam=lam, trace=trace,
                    raw=dict(u=[raw[c["u"]] for c in self.col], r=(raw[self.col[0]["r"]] if self.J == 1 else np.concatenate([raw[c["r"]] for c in self.col])),
                             v=[raw[c["v"]] for c in self.col]),
                    balance=0.0, residual=resid, status=problem.status, solver=solver, iters=stats.num_iters,
                    solve_time=stats.solve_time, raw_violation=raw_violation, cap_duals=d_all.copy(), rec_units=rec_units, used=used)

    def successor_cost(self, lam, wage):
        return lam * (self.g + self.tau * wage)

    def gradients(self, lam, wage):
        zp = lam * self.s * (self.p - self.ell * wage)
        price = lam * (self.s * wage * self.k + self.xibar)
        grad = np.zeros(self.n)
        if not self.sf:
            h = np.maximum(0, zp) - lam * (self.g + self.tau * wage) * self.m
            for c in self.col:
                grad[c["u"]] = h - price * self.m
                grad[c["r"]] = -price * self.a
                grad[c["v"]] = h - price * self.phi * self.m
                if self.upkeep:
                    grad[c["s"]] = -price * self.a * self.upkeep
            grad = grad - self.Qm.T @ (lam * self.tq)
            return h, grad, zp
        h = np.maximum(0, zp)
        succ = self.successor_cost(lam, wage)
        m = self.m
        for c in self.col:
            if self.successor == "handoff":
                grad[c["u"]], grad[c["y"]] = h, -succ - price
            else:
                grad[c["u"]], grad[c["y"]] = h - succ * m, -price
            grad[c["r"]] = -price * self.a
            grad[c["v"]] = h - succ * m - price * self.phi * m
            if self.upkeep:
                grad[c["s"]] = -price * self.a * self.upkeep
        grad = grad - self.Qm.T @ (lam * self.tq) - self.Hm.T @ (lam * self.tq_hand)
        return h, grad, zp

    def cutoff(self, grad, lam):
        t = self.t
        base, _ = self.tangent(grad, "none")
        if np.all(self.E == 0):
            return 0.0, np.nan
        nb_row = self.b_rhs.size // t
        nb_col = self.n // t
        unit = self.Rg.T @ lam
        B = sp.diags(np.tile(lam, nb_row)) @ self.B @ sp.diags(1 / np.tile(lam, nb_col))
        dummy = -unit / np.tile(lam, nb_col)
        dual_rows = sp.hstack([-B.T, sp.csr_matrix(dummy[:, None])], format="csr")
        prices = grad / np.tile(lam, nb_col)
        positive = np.flatnonzero(base.x > 1e-10)
        active = self.b_rhs - self.B @ base.x < 1e-9
        dual = _linprog(np.r_[np.zeros(nb_row * t), 1], A_ub=dual_rows, b_ub=-prices, A_eq=dual_rows[positive], b_eq=-prices[positive],
                       bounds=[(0, None if flag else 0) for flag in active] + [(0, None)])
        if not dual.success:
            d0 = np.maximum(0, -base.ineqlin.marginals)
            red = grad - self.B.T @ d0
            relax = np.where((base.x <= 1e-10) & (np.asarray(unit).ravel() == 0) & (red > 0) & (red <= 1e-8), red, 0.0) / np.tile(lam, nb_col)
            print(f"[XP.cutoff] multiplier LP solved again with {int(np.sum(relax > 0))} sub-tolerance reduced costs", flush=True)
            dual = _linprog(np.r_[np.zeros(nb_row * t), 1], A_ub=dual_rows, b_ub=-prices + relax, A_eq=dual_rows[positive], b_eq=-prices[positive],
                           bounds=[(0, None if flag else 0) for flag in active] + [(0, None)])
        if not dual.success:
            dual = linprog(np.r_[np.zeros(nb_row * t), 1], A_ub=dual_rows, b_ub=-prices, A_eq=dual_rows[positive], b_eq=-prices[positive],
                           bounds=[(0, None if flag else 0) for flag in active] + [(0, None)], method="highs-ds")
            print(f"[XP.cutoff] multiplier LP solved at HiGHS's default tolerances (1e-7): {dual.message[:60]}", flush=True)
        assert dual.success, dual.message
        ratio = _linprog(np.r_[-grad, -base.fun], A_ub=sp.hstack([self.B, sp.csr_matrix(-self.b_rhs[:, None])]),
                        b_ub=np.zeros(nb_row * t), A_eq=[np.r_[unit, 0]], b_eq=[1])
        if not ratio.success or abs(max(0, -ratio.fun) - dual.fun) >= 5e-7:
            slack = self.b_rhs - self.B @ base.x
            matrix = sp.vstack([self.B, -sp.eye(nb_col * t)])
            column = np.r_[slack, base.x]
            ratio = _linprog(np.r_[-grad, 0], A_ub=sp.hstack([matrix, -column[:, None]]), b_ub=np.zeros(matrix.shape[0]),
                            A_eq=[np.r_[unit, 0]], b_eq=[1], bounds=[(None, None)] * (nb_col * t) + [(0, None)])
        if not ratio.success:
            _, v0 = self.tangent(grad, "none")
            ratio = _linprog(np.r_[-grad, max(v0, -base.fun)], A_ub=sp.hstack([self.B, sp.csr_matrix(-self.b_rhs[:, None])]),
                            b_ub=np.zeros(nb_row * t), A_eq=[np.r_[unit, 0]], b_eq=[1])
            if not ratio.success:
                print(f"[XP.cutoff] no Charnes-Cooper primal; dual value {dual.fun:.8f} reported alone", flush=True)
                return dual.fun, np.nan
        primal = max(0, -ratio.fun)
        assert abs(primal - dual.fun) < 1e-5, (primal, dual.fun)
        return dual.fun, primal
