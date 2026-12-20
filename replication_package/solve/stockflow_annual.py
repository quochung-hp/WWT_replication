"""The annual economy under the stock-flow law: the cutoff formula and checks of its conditions.
"""
import stockflow_env
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import annual
from common import solve_logged, write_csv, LOG_FIELDS

OUT = stockflow_env.RESULTS / "stockflow_annual"
C_REF = 0.05
REC = 1e-7
WINDOW = 2069


def build(design, hours):
    P, years, *_ = annual.planner(design, hours / annual.THETA)
    return P, np.asarray(years)


def makes_records(P, c):
    a = P.solve(c, True)
    yes = bool(np.max(a["raw"]["r"][:P.t - 1]) > REC)
    if yes and a["status"] != "optimal":
        b = P.solve(c, True, solver="SCS")
        yes = bool(np.max(b["raw"]["r"][:P.t - 1]) > REC)
    return yes


def bisect_records(P, lo=0.0, hi=None, tol=1e-5, start=None):
    makes = lambda c: makes_records(P, c)
    n = 0
    if start is not None and start > 0:
        lo_, hi_ = 0.98 * start, 1.02 * start
        if makes(lo_) and not makes(hi_):
            lo, hi = lo_, hi_
        n += 2
    if hi is None:
        if not makes(0.0):
            return 0.0, 1
        hi = 3.0
        while makes(hi):
            hi *= 2
            n += 1
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        n += 1
        lo, hi = (mid, hi) if makes(mid) else (lo, mid)
    return 0.5 * (lo + hi), n


def lpform(P, base):
    lam, wage = base["lam"], base["trace"]["F_L"]
    price = lam * (P.s * wage * P.k + P.xibar)
    rows = P.rows["mentor"]
    gam_cl = np.maximum(base["cap_duals"][rows], 0)
    lp, _ = P.tangent(base["grad0"], "none")
    gam_lp = np.maximum(0, -lp.ineqlin.marginals)[rows]
    Qw = np.r_[1.0, np.cumprod(P.cont[:-1])]
    out = {}
    for tag, gam in (("clarabel", gam_cl), ("lp", gam_lp)):
        full = gam + price
        tail = np.cumsum((Qw * P.m * full)[::-1])[::-1]
        num = P.lam * tail / Qw - P.a * full
        v = num / lam
        out[tag] = max(0.0, float(v.max()))
        out[tag + "_date"] = int(np.argmax(v))
    tr = base["trace"]
    hpos, succ = np.maximum(0, lam * P.s * (P.p - P.ell * wage)), P.successor_cost(lam, wage)
    bracket = hpos - P.m * succ - P.phi * P.m * (gam_cl + price)
    out.update(positions_kept_every_date=bool((tr["u"] > 1e-9).all()), lessons_every_date=bool((tr["y"] > 1e-9).all()),
               record_users_worth_handoffs=bool((bracket >= -1e-12).all()), first_date_without_lessons=int(np.argmax(tr["y"] <= 1e-9)) if (tr["y"] <= 1e-9).any() else None)
    return out


def cell(task):
    tag, law, hours, kw = task
    t0 = time.time()
    design = stockflow_env.sd("stationary", law=law, **kw)
    P0, years = build(design, hours)
    P1, _ = build(design, 20.0)
    logs, R = [], {}
    for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
        res, row = solve_logged(P, C_REF if rec else 0.0, rec, f"{tag}|{hours:g}|{name}", "stockflow_annual", f"annual/{law}")
        logs.append(row)
        R[name] = res
    W = float(np.sum(P0.weight))
    ce = lambda d: 100 * np.expm1(d / W)
    G, D, Rg, G1 = (R["Va0"]["lo"] - R["V00"]["lo"], R["V01"]["lo"] - R["V00"]["lo"], R["Va1"]["lo"] - R["Va0"]["lo"], R["Va1"]["lo"] - R["V01"]["lo"])
    dual, primal = P0.cutoff(R["V00"]["grad0"], R["V00"]["lam"])
    w = years <= WINDOW
    t0r, tar = R["V00"]["trace"], R["Va0"]["trace"]
    rec_years = years[tar["r"] > 1e-6]
    binds = years[t0r["slack"] < 1e-9 * np.maximum(P0.E, 1e-12) + 1e-12]
    out = dict(tag=tag, law=law, hours=hours, **{k: str(v) for k, v in kw.items()}, cstar=dual, cstar_primal=primal, cstar_months=180 * dual,
               G=ce(G), D=ce(D), R=ce(Rg), G1=ce(G1), share=100 * (G - G1) / D if D > 1e-12 else np.nan,
               mastery_no=100 * float(np.mean(t0r["q"][w] / P0.cover[w])), mastery_rec=100 * float(np.mean(tar["q"][w] / P0.cover[w])),
               records=f"{rec_years.min()}-{rec_years.max()}" if len(rec_years) else "none",
               binds_from=int(binds.min()) if len(binds) else None, weight=W,
               status="|".join(R[k]["status"] for k in R), scs_gap_rel_max=max(float(r.get("gap_rel", np.nan)) for r in logs),
               certified_width_max=max(R[k]["hi"] - R[k]["lo"] for k in R))
    if law == "stockflow":
        if P0.close_records:
            out.update({f"lpform_{k}": v for k, v in lpform(P0, R["V00"]).items()})
        b, n = bisect_records(P0, start=dual)
        out.update(bisection=b, bisection_solves=n, gap_lp_bisection=abs(b - dual))
    out["seconds"] = time.time() - t0
    return out, logs


def run(tasks, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(cell, tasks))
    return pd.DataFrame([r for r, _ in res]), [x for _, lg in res for x in lg]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["b1", "b2", "b3", "all"])
    ap.add_argument("--workers", type=int, default=12)
    A = ap.parse_args()
    stockflow_env.keep_awake()
    OUT.mkdir(parents=True, exist_ok=True)
    parts = ["b1", "b2", "b3"] if A.part == "all" else [A.part]
    for part in parts:
        t0 = time.time()
        if part == "b1":
            tasks = [("b1", "capacity", h, {}) for h in (12.0, 13.0)]
        elif part == "b2":
            tasks = [("b2", "stockflow", h, {}) for h in (12.0, 13.0)]
        else:
            tasks = [("b3", "stockflow", h, dict(close_records=cr, successor=sc)) for h in (12.0, 13.0)
                     for cr in (True, False) for sc in ("handoff", "position")]
        df, log = run(tasks, A.workers)
        df.to_csv(OUT / f"{part}.csv", index=False)
        write_csv(OUT / f"{part}_solver_log.csv", log, LOG_FIELDS)
        pd.set_option("display.width", 250)
        print(f"== {part} ({time.time() - t0:.0f}s)\n" + df.drop(columns=[c for c in ("weight",) if c in df]).T.to_string(), flush=True)


if __name__ == "__main__":
    main()
