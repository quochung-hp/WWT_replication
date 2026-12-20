"""A fast solver of the annual economy for repeated solves: cutoffs by bisection and break-even half-lives.
"""
from __future__ import annotations

import os
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
LAW = os.environ.get("WWT_LAW", "stockflow")
MU_RULE = os.environ.get("WWT_MU_RULE", "f")
CLOSURE = os.environ.get("WWT_CLOSURE", "chosen_noreserve")
CLOSURES = ("random", "chosen", "chosen_noreserve", "chosen_net")
assert CLOSURE in CLOSURES, CLOSURE

import bench
from bench import np, pd
import cvxpy as cp

INP = bench.PKG / "data" / "inputs"
_D = pd.read_csv(INP / "demographic_paths.csv")
_D = _D[_D.sector == "Manufacturing"]
SHARE = float(pd.read_csv(INP / "occupational_proxies.csv").set_index("sector").loc["Manufacturing", "broad_share"])
THETA, H = 200.0, 1800.0
REQ = 12.35078696849099


def demography(cont="stationary", last=2299):
    nodes, ages = sorted(_D.year.unique()), sorted(_D.age_lo.unique())
    emp, yrs = _D.pivot(index="year", columns="age_lo", values="employment_thousands"), np.arange(2025, 2071)
    tab = {a: np.interp(yrs, nodes, emp[a].to_numpy()) for a in ages}
    x = {a: float(_D[(_D.year == 2025) & (_D.age_lo == a)].separation_events_per_worker_year.iloc[0]) for a in ages}
    W, M = sum(tab.values()), sum(tab[a] for a in ages if 45 <= a <= 60)
    ex = sum(tab[a] * x[a] for a in ages) / W
    n, g = last - 2070, (W[-1] / W[-6]) ** 0.2 if cont == "contracting" else 1.0
    f = g ** np.arange(1, n + 1)
    return np.r_[W, W[-1] * f] / W[0], np.r_[M, M[-1] * f] / W[0], np.r_[ex, np.full(n, ex[-1])], W[0] * 1000


def solve(hours, c, records, *, cont="stationary", a=0.5, lam=1.0, half=None, upkeep=0.0, U0=1.0, types=None, fix_r=None, rebate=None, tq=None,
          f=0.5, chi=0.5, disc=1.0, last=2299, solver="CLARABEL", relax_people=False, tau=0.1, law=None, successor="handoff", close_records=True,
          tq_hand=None, mu_rule=None, closure=None):
    law = LAW if law is None else law
    if law == "stockflow":
        return _solve_sf(hours, c, records, cont=cont, a=a, lam=lam, half=half, upkeep=upkeep, U0=U0, types=types, fix_r=fix_r, rebate=rebate, tq=tq,
                         f=f, chi=chi, disc=disc, last=last, solver=solver, relax_people=relax_people, tau=tau, successor=successor,
                         close_records=close_records, tq_hand=tq_hand, mu_rule=mu_rule, closure=closure)
    assert law == "capacity", law
    assert (CLOSURE if closure is None else closure) == "random", "chosen closure belongs to the stock-flow law"
    W, M, ex, pop = demography(cont, last)
    T, Q, mu = len(W), SHARE * W, f * ex
    s, beta = 1 / 15, 0.97
    K0 = 0.8 * ((0.4 / 0.6) / 15 / (1 / 0.97 - 0.97)) ** (1 / 0.6)
    d = 1.0 if half is None or np.isinf(half) else 2 ** (-1 / half)
    types = types or [(1.0, hours, U0)]
    cons, q_tot, use_tot, rec_tot, paths = [], 0, 0, 0, []
    for mass, h, u0 in types:
        u, r, v = (cp.Variable(T, nonneg=True) for _ in range(3))
        U = cp.Variable(T + 1)
        q, Qj, lessons = u + v, mass * Q, mass * np.asarray(h) * M / THETA
        people = u + r <= ({False: U[:-1], True: Qj + 1.0}[relax_people] if relax_people != "later" else cp.hstack([U[0], Qj[1:] + 1.0]))
        cons += [U[0] == u0 * Qj[0], U[1:] == d * u + (1 - d) * Qj, people, q <= Qj]
        use = cp.multiply(mu, u) + a * r + (1 - lam) * cp.multiply(mu, v)
        if upkeep:
            S = cp.Variable(T, nonneg=True)
            cons += [S[0] == 0, S[1:] <= S[:-1] + r[:-1], v <= S + r]
            use, rec = use + a * upkeep * S, r + upkeep * S
        else:
            S = cp.Variable(T + 1)
            cons += [S[0] == 0, S[1:] == d * (S[:-1] + r), v <= S[:-1] + r]
            rec = r
        mentor = use <= lessons
        cons.append(mentor)
        if fix_r is not None:
            cons.append(r == np.asarray(fix_r))
        elif not records:
            cons.append(r == 0)
        q_tot, use_tot, rec_tot = q_tot + q, use_tot + use, rec_tot + rec
        paths.append(dict(u=u, r=r, v=v, U=U, S=S, mentor=mentor, people=people, Q=Qj, E=lessons))
    z, C, K, L, F = cp.Variable(T, nonneg=True), cp.Variable(T), cp.Variable(T + 1), cp.Variable(T, nonneg=True), cp.Variable(T)
    inv = K[1:] - beta * K[:-1]
    bill = (0 if tq is None else cp.multiply(np.asarray(tq), q_tot)) - (np.zeros(T) if rebate is None else np.asarray(rebate))
    cons += [K[0] == K0, inv[:-1] >= 0, inv[-1] == 0, z <= q_tot, L == W - 15 * tau * cp.multiply(mu, q_tot) - 0.5 * z - chi * THETA / H * use_tot,
             cp.PowCone3D(L, K[:-1], F, 0.6), C + inv + 0.05 * cp.multiply(mu, q_tot) + c * rec_tot + bill <= s * (z + F / 0.6)]
    w = W * (beta * disc) ** np.arange(T) / 15
    pr = cp.Problem(cp.Maximize(w @ cp.log(C / (s * W))), cons)
    kw = dict(canon_backend=cp.SCIPY_CANON_BACKEND)
    if solver == "CLARABEL":
        try:
            pr.solve(solver="CLARABEL", tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=500, **kw)
        except cp.error.SolverError:
            pr.solve(solver="CLARABEL", tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9, max_iter=500, **kw)
    else:
        pr.solve(solver="SCS", eps_abs=1e-9, eps_rel=1e-9, max_iters=400_000, **kw)
    n = lambda x: np.asarray(x.value, float)
    Cv, Lv, Kv = n(C), n(L), n(K)
    out = dict(V=float(pr.value), W=float(w.sum()), status=pr.status, years=np.arange(2025, 2025 + T), pop=pop, mu=mu, Q=Q, C=Cv, Lam=w / Cv, F_L=(Kv[:-1] / Lv) ** 0.4,
               rec=n(rec_tot), types=[{k: (n(x) if hasattr(x, "value") else x) for k, x in p.items() if k not in ("mentor", "people")}
                                      | dict(gamma=np.asarray(p["mentor"].dual_value, float), people=np.asarray(p["people"].dual_value, float)) for p in paths])
    out.update(out["types"][0])
    return out


def handoff_rate(f, ex, W, rule):
    if rule in (None, "f"):
        return f * ex
    g = np.r_[1 - W[1:] / W[:-1], 0.0]
    g[-1] = g[-2]
    assert rule in ("f_net", "minus_g"), rule
    return f * (ex - g) if rule == "f_net" else f * ex - g


def _solve_sf(hours, c, records, *, cont, a, lam, half, upkeep, U0, types, fix_r, rebate, tq, f, chi, disc, last, solver, relax_people, tau,
              successor, close_records, tq_hand, mu_rule, closure=None):
    W, M, ex, pop = demography(cont, last)
    T, Q = len(W), SHARE * W
    clo = CLOSURE if closure is None else closure
    assert clo in CLOSURES, clo
    s, beta = 1 / 15, 0.97
    K0 = 0.8 * ((0.4 / 0.6) / 15 / (1 / 0.97 - 0.97)) ** (1 / 0.6)
    d = 1.0 if half is None or np.isinf(half) else 2 ** (-1 / half)
    if clo == "random":
        mu = handoff_rate(f, ex, W, MU_RULE if mu_rule is None else mu_rule)
        gk = np.r_[np.minimum(1.0, W[1:] / W[:-1]), 1.0]
        gR = gk if close_records else np.ones(T)
    else:
        assert (MU_RULE if mu_rule is None else mu_rule) == "f" and close_records, "mu_rule and close_records belong to random closure"
        g = np.r_[0.0, 1 - W[1:] / W[:-1]]
        assert g.min() > -1e-12
        g = np.maximum(g, 0.0)
        mu = f * ex if clo == "chosen_net" else g + (1 - g) * (f * ex)
        gk = gR = np.ones(T)
        if clo == "chosen_net":
            g25 = max(0.0, 1 - (W[5] / W[0]) ** (1 / 5))
            hscale = (mu[0] - g25) / mu[0]
            mu = mu.copy()
            mu[0] -= g25
    hscale = hscale if clo == "chosen_net" else 1.0
    noreserve = clo == "chosen_noreserve"
    types = types or [(1.0, hours, U0)]
    cons, q_tot, use_tot, rec_tot, hand_tot, paths = [], 0, 0, 0, 0, []
    for mass, h, u0 in types:
        u, r, v, y = (cp.Variable(T, nonneg=True) for _ in range(4))
        U = cp.Variable(T + 1)
        q, Qj, lessons = u + v, mass * Q, mass * np.asarray(h) * hscale * M / THETA
        Uh = {False: U[:-1], True: Qj + 1.0}[relax_people] if relax_people != "later" else cp.hstack([U[0], Qj[1:] + 1.0])
        keep = u <= cp.multiply(1 - mu, Uh - r) + y
        teach = y <= cp.multiply(mu, Uh - r)
        cons += [U[0] == u0 * Qj[0], U[1:] == cp.multiply(gk, d * u + (1 - d) * Qj), keep, teach, q <= Qj]
        use = y + a * r + (1 - lam) * cp.multiply(mu, v)
        hand = y + cp.multiply(mu, v) if successor == "handoff" else cp.multiply(mu, q)
        if upkeep:
            S = cp.Variable(T, nonneg=True)
            cons += [S[0] == 0, S[1:] <= cp.multiply(gR[:-1], S[:-1] + r[:-1]), (v == S + r) if noreserve else (v <= S + r)]
            use, rec = use + a * upkeep * S, r + upkeep * S
        elif noreserve:
            S = cp.Variable(T + 1, nonneg=True)
            cons += [S[0] == 0, S[1:] <= cp.multiply(gR * d, S[:-1] + r), v == S[:-1] + r]
            rec = r
        else:
            S = cp.Variable(T + 1)
            cons += [S[0] == 0, S[1:] == cp.multiply(gR * d, S[:-1] + r), v <= S[:-1] + r]
            rec = r
        mentor = use <= lessons
        cons.append(mentor)
        if fix_r is not None:
            cons.append(r == np.asarray(fix_r))
        elif not records:
            cons.append(r == 0)
        q_tot, use_tot, rec_tot, hand_tot = q_tot + q, use_tot + use, rec_tot + rec, hand_tot + hand
        paths.append(dict(u=u, r=r, v=v, y=y, U=U, S=S, mentor=mentor, people=keep, teach=teach, Q=Qj, E=lessons))
    z, C, K, L, F = cp.Variable(T, nonneg=True), cp.Variable(T), cp.Variable(T + 1), cp.Variable(T, nonneg=True), cp.Variable(T)
    inv = K[1:] - beta * K[:-1]
    bill = (0 if tq is None else cp.multiply(np.asarray(tq), q_tot)) + (0 if tq_hand is None else cp.multiply(np.asarray(tq_hand), hand_tot)) \
        - (np.zeros(T) if rebate is None else np.asarray(rebate))
    cons += [K[0] == K0, inv[:-1] >= 0, inv[-1] == 0, z <= q_tot, L == W - 15 * tau * hand_tot - 0.5 * z - chi * THETA / H * use_tot,
             cp.PowCone3D(L, K[:-1], F, 0.6), C + inv + 0.05 * hand_tot + c * rec_tot + bill <= s * (z + F / 0.6)]
    w = W * (beta * disc) ** np.arange(T) / 15
    pr = cp.Problem(cp.Maximize(w @ cp.log(C / (s * W))), cons)
    kw = dict(canon_backend=cp.SCIPY_CANON_BACKEND)
    if solver == "CLARABEL":
        try:
            pr.solve(solver="CLARABEL", tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=500, **kw)
        except cp.error.SolverError:
            pr.solve(solver="CLARABEL", tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9, max_iter=500, **kw)
    else:
        pr.solve(solver="SCS", eps_abs=1e-9, eps_rel=1e-9, max_iters=400_000, **kw)
    n = lambda x: np.asarray(x.value, float)
    Cv, Lv, Kv = n(C), n(L), n(K)
    out = dict(V=float(pr.value), W=float(w.sum()), status=pr.status, years=np.arange(2025, 2025 + T), pop=pop, mu=mu, Q=Q, C=Cv, Lam=w / Cv, F_L=(Kv[:-1] / Lv) ** 0.4,
               rec=n(rec_tot), hand=n(hand_tot) if hasattr(hand_tot, "value") else np.zeros(T), law="stockflow",
               types=[{k: (n(x) if hasattr(x, "value") else x) for k, x in p.items() if k not in ("mentor", "people", "teach")}
                      | dict(gamma=np.asarray(p["mentor"].dual_value, float), people=np.asarray(p["people"].dual_value, float),
                             teach=np.asarray(p["teach"].dual_value, float)) for p in paths])
    out.update(out["types"][0])
    return out


LOG = []


def solve2(label, *args, **kw):
    t = time.time()
    x = solve(*args, **kw)
    ta = time.time() - t
    t = time.time()
    try:
        y = solve(*args, solver="SCS", **kw)
        x["V2"], st, gap = y["V"], y["status"], abs(y["V"] - x["V"]) / max(abs(x["V"]), 1e-12)
    except Exception as e:
        x["V2"], st, gap = np.nan, f"failed: {e!r}"[:80], np.nan
    LOG.append(dict(problem=label, status=x["status"], objective=x["V"], second_solver="SCS", second_objective=x["V2"], second_status=st, gap_rel=gap,
                    runtime_s=ta, second_runtime_s=time.time() - t, flag="" if gap < 1e-6 else "SCS differs by more than 1e-6 or failed"))
    return x


def ce(d, W):
    return 100 * np.expm1(d / W)


def xp(hours, *, cont="stationary", half=None, a=0.5, lam=1.0, upkeep=0.0, U0=1.0, f=0.5, chi=0.5):
    import jobpool
    d = bench.nd(cont, f=f, chi=chi) if half is None or np.isinf(half) else bench.XDesign(continuation=cont, end=bench.END, half=half, f=f, chi=chi)
    kw = dict(upkeep=upkeep, upkeep_mode="lapse") if upkeep else {}
    return jobpool.xbuild(d, hours, U0_share=U0, lam=lam, a=a, **kw)[0]


def cutoff_lp(base, hours, **kw):
    X = xp(hours, **kw)
    try:
        return float(X.cutoff(X.gradients(base["Lam"], base["F_L"])[1], base["Lam"])[0])
    except AssertionError as exc:
        first = exc
    r = X.solve(0.0, False)
    try:
        v = float(X.cutoff(X.gradients(r["lam"], r["trace"]["F_L"])[1], r["lam"])[0])
        print(f"[fast.cutoff_lp] multiplier LP at fast.py's prices failed ({first}); cutoff at XP's own optimum", flush=True)
        return v
    except AssertionError:
        half = kw.get("half")
        if half is None or not np.isfinite(half):
            raise
    for shift in (1e-6, -1e-6, 1e-5):
        kw2 = dict(kw, half=half * (1 + shift))
        X2 = xp(hours, **kw2)
        b2 = solve(hours, 0.0, False, **kw2)
        for src in ("fast.py", "XP"):
            if src == "XP":
                r2 = X2.solve(0.0, False)
                lam2, fl2 = r2["lam"], r2["trace"]["F_L"]
            else:
                lam2, fl2 = b2["Lam"], b2["F_L"]
            try:
                v = float(X2.cutoff(X2.gradients(lam2, fl2)[1], lam2)[0])
            except AssertionError:
                continue
            print(f"[fast.cutoff_lp] multiplier LP infeasible at half-life {half:.16g} at both prices ({first}); cutoff at "
                  f"{kw2['half']:.16g}, {src} prices", flush=True)
            return v
    raise first


def records_at(hours, c, **kw):
    x = solve(hours, c, True, **kw)
    return float(max(t["r"][:-1].max() for t in x["types"])), x["V"]


def bisect_c(hours, cstar, tol=2e-5, rec=1e-6, **kw):
    V0 = solve(hours, 0.0, False, **kw)["V"]

    def test(c):
        r, v = records_at(hours, c, **kw)
        return r > rec and v - V0 > 1e-11
    if cstar < 1e-6:
        return 0.0 if not test(1e-4) else np.nan
    lo, hi = 0.97 * cstar, 1.03 * cstar + 1e-4
    if not test(lo) or test(hi):
        lo, hi = 0.8 * cstar, 1.2 * cstar + 1e-3
        if not test(lo) or test(hi):
            return np.nan
    while hi - lo > tol:
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if test(m) else (lo, m)
    return 0.5 * (lo + hi)


def _wedge_sf(hours, c, sigma, trainee, tol, iters, **kw):
    reb = tqh = None
    tau = kw.get("tau", 0.1)
    for it in range(1, iters + 1):
        x = solve(hours, c / sigma, True, rebate=reb, tq_hand=tqh, **kw)
        n_tqh = ((1 - sigma) / sigma) * (0.05 + tau * x["F_L"]) if trainee else np.zeros(len(x["u"]))
        n_reb = (1 / sigma - 1) * c * x["rec"] + (n_tqh * x["hand"] if trainee else 0.0)
        res = max(np.max(np.abs(n_reb - (0 if reb is None else reb))), np.max(np.abs(n_tqh - (0 if tqh is None else tqh))))
        reb, tqh = n_reb, (n_tqh if trainee else None)
        if res < tol:
            break
    return x, it, res


def delta(h):
    return 1 - 2 ** (-1 / h)


def four(label, hours, c=0.05, e1=20.0, scs=True, **kw):
    k1 = dict(kw)
    if kw.get("types"):
        k1["types"] = [(m, e1, s) for m, _, s in kw["types"]]
    S = solve2 if scs else (lambda label, *a, **k: solve(*a, **k) | dict(V2=np.nan))
    R = {n: S(f"{label}|{n}", h, c if rec else 0.0, rec, **k) for n, h, rec, k in
         (("V00", hours, False, kw), ("Va0", hours, True, kw), ("V01", e1, False, k1), ("Va1", e1, True, k1))}
    v, W = {n: x["V"] for n, x in R.items()}, R["V00"]["W"]
    G, D, Rg, G1 = v["Va0"] - v["V00"], v["V01"] - v["V00"], v["Va1"] - v["Va0"], v["Va1"] - v["V01"]
    v2 = {n: x["V2"] for n, x in R.items()}
    return dict(G=ce(G, W), D=ce(D, W), R=ce(Rg, W), G1=ce(G1, W), share=100 * (G - G1) / D if D > 1e-9 else np.nan, weight=W,
                G_value=G, D_value=D, G1_value=G1, G_scs=ce(v2["Va0"] - v2["V00"], W), D_scs=ce(v2["V01"] - v2["V00"], W), R_scs=ce(v2["Va1"] - v2["Va0"], W),
                identity_cross_solver=abs((v2["Va1"] - v2["Va0"]) - (D - G + G1)), status="|".join(x["status"] for x in R.values())), R


def wedge(hours, c, sigma, trainee=False, tol=1e-10, iters=40, **kw):
    if (kw.get("law") or LAW) == "stockflow":
        return _wedge_sf(hours, c, sigma, trainee, tol, iters, **kw)
    reb = tq = None
    for it in range(1, iters + 1):
        x = solve(hours, c / sigma, True, rebate=reb, tq=tq, **kw)
        q = x["u"] + x["v"]
        n_tq = ((1 - sigma) / sigma) * x["mu"] * (0.05 + 0.1 * x["F_L"]) if trainee else np.zeros(len(q))
        n_reb = (1 / sigma - 1) * c * x["rec"] + (n_tq * q if trainee else 0.0)
        res = max(np.max(np.abs(n_reb - (0 if reb is None else reb))), np.max(np.abs(n_tq - (0 if tq is None else tq))))
        reb, tq = n_reb, (n_tq if trainee else None)
        if res < tol:
            break
    return x, it, res
