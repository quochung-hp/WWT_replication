"""The transition with and without records, at the plant not yet short and the plant already short, and the
reference problem (results/benchmark/stockflow/transition/).

    python solve/transition.py transition refproblem [--workers N]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import traceback

os.environ.setdefault("WWT_OUT", "out_stockflow")
import stockflow_env
from stockflow_env import PKG, RESULTS, keep_awake

sys.path.insert(0, str(PKG / "solve"))
import bench
from bench import np, pd, replace
from scipy import sparse as sp

import annual
import annual_design as an
import jobs
from common import SDesign, solve_logged
from gmodel import _linprog

OUT = RESULTS / "transition"
MONTHS = 180.0
THETA, H = 200.0, 1800.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def spans(years):
    years = [int(y) for y in years]
    if not years:
        return "none"
    out, a, b = [], years[0], years[0]
    for y in years[1:]:
        if y == b + 1:
            b = y
            continue
        out.append(f"{a}" if a == b else f"{a}-{b}")
        a = b = y
    out.append(f"{a}" if a == b else f"{a}-{b}")
    return ", ".join(out)


def pool(fn, tasks, workers, label):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out, logs, fails, t0 = {}, [], [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, t): t[0] for t in tasks}
        for f in as_completed(futs):
            try:
                key, res, lg = f.result()
            except Exception as exc:
                fails.append((futs[f], repr(exc)))
                continue
            if isinstance(res, dict) and "error" in res:
                fails.append((key, res["error"]))
                continue
            out[key] = res
            logs += lg
    log(f"{label}: {len(tasks)} jobs, {len(fails)} failed, {time.time() - t0:.0f} s")
    for k, e in fails:
        print(f"FAILED {k}:\n{e}", flush=True)
    return out, logs, fails


def guarded(fn):
    def run(task):
        try:
            return fn(task)
        except Exception:
            return task[0], dict(error=traceback.format_exc()), []
    run.__name__, run.__qualname__, run.__module__ = fn.__name__, fn.__qualname__, fn.__module__
    return run


def save(name, obj=None, rows=None, logrows=None):
    OUT.mkdir(parents=True, exist_ok=True)
    if obj is not None:
        with open(OUT / f"{name}.pkl", "wb") as fh:
            pickle.dump(obj, fh)
    if rows is not None:
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    if logrows:
        pd.DataFrame(logrows).to_csv(OUT / f"{name}_solver_log.csv", index=False)


def lp_multipliers(B0, b_rhs, grad, lam, unit, tangent, nrb):
    t = lam.size
    base, _ = tangent(grad, "none")
    nb = B0.shape[1] // t
    B = sp.diags(np.tile(lam, nrb)) @ B0 @ sp.diags(1 / np.tile(lam, nb))
    dual_rows = sp.hstack([-B.T, sp.csr_matrix((-unit / np.tile(lam, nb))[:, None])], format="csr")
    prices = grad / np.tile(lam, nb)
    positive = np.flatnonzero(base.x > 1e-10)
    active = b_rhs - B0 @ base.x < 1e-9
    dual = _linprog(np.r_[np.zeros(nrb * t), 1], A_ub=dual_rows, b_ub=-prices, A_eq=dual_rows[positive], b_eq=-prices[positive],
                    bounds=[(0, None if f else 0) for f in active] + [(0, None)])
    hd = (np.maximum(0, -base.ineqlin.marginals).reshape(nrb, t) / lam)
    out = dict(lp_success=bool(dual.success), base_x=base.x.reshape(nb, t), base_duals=hd)
    if dual.success:
        out.update(value=float(dual.fun), mult=dual.x[:-1].reshape(nrb, t))
    return out


def xp_multipliers(X, grad, lam):
    return lp_multipliers(X.B, X.b_rhs, grad, lam, np.asarray(X.Rg.T @ lam).ravel(), X.tangent, X.b_rhs.size // X.t)


def planner_multipliers(P, grad, lam):
    t = P.t
    unit = np.r_[np.zeros(t), lam, np.zeros((P.nb - 2) * t)]
    return lp_multipliers(P.B, P.b_rhs, grad, lam, unit, P.tangent, P.nrb)


ROWS = ("keep", "teach", "access", "positions", "mentor")


A_GRID = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 1.5, 1.75, 2.0, 3.0, 4.0)
LAMS = (0.25, 0.5, 0.75, 1.0)
PAIR_MULT = ((0.125, 0.25), (0.25, 0.5), (0.5, 1.0))


def fc_req():
    import pressure as e2
    return e2.req()


class CutC:

    def __init__(self, hours, variant, k, cont, U0=1.0):
        import fast as F
        self.F, self.h, self.v, self.k, self.U0, self.cont, self.c = F, hours, variant, k, U0, cont, {}
        self.base = F.solve(hours, 0.0, False, U0=U0, cont=cont) if variant == "upkeep" else None

    def __call__(self, half):
        F = self.F
        if half not in self.c:
            kw = dict(a=self.k, U0=self.U0, cont=self.cont)
            if np.isinf(half):
                b = self.base or F.solve(self.h, 0.0, False, U0=self.U0, cont=self.cont)
                self.c[half] = F.cutoff_lp(b, self.h, **kw)
            elif self.v == "upkeep":
                self.c[half] = F.cutoff_lp(self.base, self.h, upkeep=F.delta(half), **kw)
            else:
                self.c[half] = F.cutoff_lp(F.solve(self.h, 0.0, False, U0=self.U0, half=half, cont=self.cont), self.h, half=half, **kw)
        return self.c[half]

    def breakeven(self, target, lo=0.2, hi=5000.0, rel=1e-4):
        if self(np.inf) <= target * (1 + 1e-9):
            return np.inf
        if self(lo) > target:
            return lo
        if self(hi) <= target:
            return np.inf
        while hi / lo > 1 + rel:
            m = math.sqrt(lo * hi)
            lo, hi = (lo, m) if self(m) > target else (m, hi)
        return math.sqrt(lo * hi)


FILES = {"four positions": (0.5, 0.05), "two positions": (1.0, 0.10), "one position": (2.0, 0.20)}
CASES = ([("file", f, h) for f in FILES for h in (11.0, 12.0, 12.5, 12.75, 13.0, 13.25, 13.5, 13.75)]
         + [("half", x, h) for x in (50.0, 20.0, 10.0, 7.5, 5.0, 3.0) for h in (12.0, 13.0)])


TRACE_KEYS = ("W", "Qbar", "E", "mu", "U", "R", "u", "r", "v", "y", "q", "z", "K", "C", "F", "F_L", "L", "output", "ordinary_output",
              "rent", "capacity_used", "untaught", "teach_dual", "keep_dual", "record_goods", "learner_goods", "net_position_margin")


@guarded
def trans_job(task):
    key, h = task
    d = bench.nd("stationary")
    P0, years, pop = jobs.build(d, h)
    P1, _, _ = jobs.build(d, 20.0)
    R, logs = {}, []
    for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
        res, row = solve_logged(P, 0.05 if rec else 0.0, rec, f"transition|transition|{h:g}|{name}", "transition", "annual/general")
        R[name] = res
        logs.append(row)
    W = float(np.sum(P0.weight))
    t = P0.t
    keep = {n: {k: np.asarray(R[n]["trace"][k], float).copy() for k in TRACE_KEYS if k in R[n]["trace"]} for n in R}
    for n in R:
        keep[n].update(lam=np.asarray(R[n]["lam"], float).copy(), lo=R[n]["lo"], hi=R[n]["hi"], status=R[n]["status"],
                       residual=R[n]["residual"], balance=R[n]["balance"])
    b = R["V00"]
    lam0, wage0 = b["lam"], b["trace"]["F_L"]
    grad0 = P0.gradients(lam0, wage0)[1]
    assert np.allclose(grad0, b["grad0"], rtol=0, atol=1e-14)
    er = np.r_[np.zeros(t), lam0, np.zeros((P0.nb - 2) * t)]

    def fixed(P, c, records):
        lp, upper = P.tangent(grad0 - c * er, "free" if records else "none")
        return float(-lp.fun), lp.x, float(upper)
    Vf = {n: fixed(P, 0.05 if rec else 0.0, rec) for n, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True))}
    Gf, Df, G1f = Vf["Va0"][0] - Vf["V00"][0], Vf["V01"][0] - Vf["V00"][0], Vf["Va1"][0] - Vf["V01"][0]
    Gp, Dp, G1p = R["Va0"]["lo"] - R["V00"]["lo"], R["V01"]["lo"] - R["V00"]["lo"], R["Va1"]["lo"] - R["V01"]["lo"]
    cst, cpr = P0.cutoff(grad0, lam0)

    def recs(c):
        lp, _ = P0.tangent(grad0 - c * er, "free")
        rr = lp.x[t:2 * t]
        return bool((rr[:-1] > 1e-7).any())
    lo_, hi_ = 0.0, 2.0
    assert recs(lo_) and not recs(hi_)
    while hi_ - lo_ > 1e-8:
        m = 0.5 * (lo_ + hi_)
        lo_, hi_ = (m, hi_) if recs(m) else (lo_, m)
    rf = Vf["Va0"][1][t:2 * t]
    fixed_out = dict(G_fixed_value=Gf, G_fixed=bench.ce(Gf, W), D_fixed=bench.ce(Df, W), G1_fixed=bench.ce(G1f, W), share_fixed=100 * (Gf - G1f) / Df,
                     G_prod=bench.ce(Gp, W), D_prod=bench.ce(Dp, W), G1_prod=bench.ce(G1p, W), share_prod=100 * (Gp - G1p) / Dp,
                     G_diff_pct=100 * (Gf / Gp - 1), G_diff_ce_pct=100 * (bench.ce(Gf, W) / bench.ce(Gp, W) - 1),
                     cstar_lp=cst, cstar_lp_primal=cpr, cstar_fixed_bisection=0.5 * (lo_ + hi_), cstar_prod_headline=np.nan,
                     records_fixed_total=float(rf.sum()), records_prod_total=float(np.sum(R["Va0"]["trace"]["r"])),
                     record_years_fixed=spans(np.asarray(years)[rf > 1e-6]),
                     record_years_prod=spans(np.asarray(years)[np.asarray(R["Va0"]["trace"]["r"]) > 1e-6]))
    a = R["Va0"]["trace"]
    K, Kb = np.asarray(a["K"]), np.asarray(b["trace"]["K"])
    inv = np.r_[K[1:] - P0.kd * K[:-1], 0.0]
    outlay = 0.05 * np.asarray(a["r"])
    j = int(np.argmax(outlay))
    ratio = np.where(inv > 1e-12, outlay / np.where(inv > 1e-12, inv, 1), np.nan)
    i40 = int(np.where(np.asarray(years) == 2040)[0][0])
    fixed_out.update(outlay_peak_year=int(years[j]), outlay_peak_pct_of_investment=float(100 * outlay[j] / inv[j]),
                     outlay_pct_of_investment_max=float(np.nanmax(ratio[:-1])), outlay_pct_max_year=int(years[int(np.nanargmax(ratio[:-1]))]),
                     outlay_peak_pct_of_output=float(100 * outlay[j] / a["output"][j]),
                     capital_2040_pct=float(100 * (K[i40] / Kb[i40] - 1)), capital_max_abs_pct_2025_2100=float(np.max(np.abs(100 * (K[:76] / Kb[:76] - 1)))),
                     consumption_2040_pct=float(100 * (a["C"][i40] / b["trace"]["C"][i40] - 1)))
    tr = b["trace"]
    s = P0.s
    FK = (1 - P0.alpha) * np.asarray(tr["F"]) / np.asarray(tr["K"])
    r_K = s * FK[1:] + P0.kd - 1
    lamv = np.asarray(b["lam"])
    r_L = lamv[:-1] / lamv[1:] - 1
    i70 = int(np.where(np.asarray(years) == 2070)[0][0])
    moments = dict(skilled_share_of_output_2025=float(s * P0.p * tr["z"][0] / tr["output"][0]),
                   skilled_share_of_output_2070=float(s * P0.p * tr["z"][i70] / tr["output"][i70]),
                   interest_2025_from_FK=float(r_K[0]), interest_2070_from_FK=float(r_K[i70]),
                   interest_2025_from_Lambda=float(r_L[0]), interest_2070_from_Lambda=float(r_L[i70]),
                   skilled_over_ordinary_marginal_2025=float(P0.p / tr["F_L"][0]),
                   skilled_over_ordinary_average_2025=float(P0.p / (tr["F"][0] / tr["L"][0])),
                   F_L_months_per_worker_year_2025=float(12 * tr["F_L"][0]))
    return key, dict(hours=h, years=np.asarray(years), pop=pop, weight=W, trace=keep, fixed=fixed_out, moments=moments,
                     cutoff_months=MONTHS * cst), logs


@guarded
def purchase_job(task):
    key, h, k = task
    P, years, pop = jobs.build(SDesign(continuation="stationary", end=stockflow_env.END, buy_k=k), h)
    out = {}
    for rec in (False, True):
        res, row = solve_logged(P, 0.05 if rec else 0.0, rec, f"transition|purchase|{h:g}|k={k:.4f}|{'records' if rec else 'none'}",
                                "transition", "annual/general")
        FL = 12 * np.asarray(res["trace"]["F_L"])
        cost = k * THETA / H * FL
        yrs = np.asarray(years)
        out["records" if rec else "none"] = dict(F_L_2025=float(FL[0]), F_L_2070=float(FL[yrs == 2070][0]), F_L_min=float(FL.min()),
                                                 F_L_max=float(FL.max()), lesson_cost_2025=float(cost[0]), lesson_cost_2070=float(cost[yrs == 2070][0]),
                                                 lesson_cost_min=float(cost.min()), lesson_cost_max=float(cost.max()), status=res["status"],
                                                 gap_rel=row.get("gap_rel"))
    return key, dict(hours=h, k=k, **out), []


def ref_problem():
    import cvxpy as cp
    captured, orig = [], cp.Problem.solve

    def wrapped(self, *a, **k):
        out = orig(self, *a, **k)
        captured.append(self)
        return out
    cp.Problem.solve = wrapped
    try:
        P0, years, pop = jobs.build(bench.nd("stationary"), 13.0)
        res = P0.solve(0.05, True)
    finally:
        cp.Problem.solve = orig
    prob = max(captured, key=lambda p_: p_.size_metrics.num_scalar_variables)
    sm = prob.size_metrics
    data, chain, inv = prob.get_problem_data(cp.CLARABEL, canon_backend=cp.SCIPY_CANON_BACKEND)
    A, b, q = data["A"], np.asarray(data["b"], float), np.asarray(data["c"], float)
    from gmodel import ANNUAL_TOL
    sol = chain.solve_via_data(prob, data, warm_start=False, verbose=False, solver_opts=dict(ANNUAL_TOL))
    dims = data.get("dims")
    out = dict(problem="13 hours, records at nine months, stationary continuation, 2025-2299",
               cvxpy_scalar_variables=int(sm.num_scalar_variables), cvxpy_scalar_eq=int(sm.num_scalar_eq_constr),
               cvxpy_scalar_leq=int(sm.num_scalar_leq_constr), cvxpy_constraint_objects=len(prob.constraints),
               power_cones=int(len(getattr(dims, "p3d", []) or [])) if dims is not None else None,
               conic_variables=int(A.shape[1]), conic_rows=int(A.shape[0]),
               conic_nonzeros=int(A.nnz), status=res["status"], certified_gap=float(res["hi"] - res["lo"]),
               certified_gap_rel=float((res["hi"] - res["lo"]) / abs(res["lo"])), reconstructed_violation=float(res["residual"]),
               stock_balance=float(res["balance"]), raw_violation=float(res["raw_violation"]), iterations=int(res["iters"]),
               objective=float(res["obj"]))
    for nm in ("status", "r_prim", "r_dual", "obj_val", "obj_val_dual", "iterations"):
        if hasattr(sol, nm):
            v = getattr(sol, nm)
            out[f"clarabel_{nm}"] = str(v) if nm == "status" else float(v)
    try:
        x, s_, z = (np.asarray(getattr(sol, nm), float) for nm in ("x", "s", "z"))
        Pm = data.get("P")
        px = (Pm @ x) if Pm is not None else 0.0
        out.update(primal_residual_inf=float(np.max(np.abs(A @ x + s_ - b))),
                   dual_residual_inf=float(np.max(np.abs(px + A.T @ z + q))),
                   primal_residual_rel=float(np.max(np.abs(A @ x + s_ - b)) / (1 + max(np.max(np.abs(b)), np.max(np.abs(A @ x)), np.max(np.abs(s_))))),
                   dual_residual_rel=float(np.max(np.abs(px + A.T @ z + q)) / (1 + max(np.max(np.abs(q)), np.max(np.abs(A.T @ z))))))
    except Exception as exc:
        out["residual_error"] = repr(exc)
    return out


def part_transition(workers):
    out, logs, fails = pool(trans_job, [(h, h) for h in (13.0, 12.0)], min(workers, 2), "transition")
    ks = pd.read_csv(RESULTS / "purchase" / "kstar.csv").set_index("hours")
    pur, _, f2 = pool(purchase_job, [((h, float(ks.kstar[h])), h, float(ks.kstar[h])) for h in (13.0, 12.0)], min(workers, 2), "purchase F_L")
    refp = ref_problem()
    log(f"reference problem: {refp}")
    save("transition", obj=dict(runs=out, purchase=pur, reference_problem=refp), logrows=logs)
    (OUT / "reference_problem.json").write_text(json.dumps(refp, indent=1), encoding="utf-8")
    rows = []
    for h, r in out.items():
        rows.append(dict(hours=h, **r["fixed"], **r["moments"]))
    pd.DataFrame(rows).to_csv(OUT / "fixed_prices.csv", index=False)
    pd.DataFrame([dict(hours=v["hours"], k=v["k"], **{f"{a}_{b}": c for a in ("none", "records") for b, c in v[a].items()}) for v in pur.values()]).to_csv(
        OUT / "purchase_FL.csv", index=False)
    return not (fails or f2)


def part_refproblem(workers):
    refp = ref_problem()
    log(f"reference problem: {refp}")
    (OUT / "reference_problem.json").write_text(json.dumps(refp, indent=1), encoding="utf-8")
    return "residual_error" not in refp


PARTS = dict(transition=part_transition, refproblem=part_refproblem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=list(PARTS))
    ap.add_argument("--workers", type=int, default=7)
    A = ap.parse_args()
    keep_awake()
    OUT.mkdir(parents=True, exist_ok=True)
    ok = True
    for p in A.parts:
        t0 = time.time()
        log(f"start {p}")
        good = PARTS[p](A.workers)
        ok &= bool(good)
        log(f"end {p}: {'clean' if good else 'FAILED JOBS'} in {(time.time() - t0) / 60:.1f} min")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
