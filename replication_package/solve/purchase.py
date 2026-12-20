"""Records against buying mentor hours at a price k: cutoffs, how much records cut the cost of the shortage, and the
smallest k at which a nine-month record pays (results/benchmark/stockflow/purchase/).
"""
import stockflow_env
import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import annual
from common import solve_logged, write_csv, LOG_FIELDS
from stockflow_annual import bisect_records

OUT = stockflow_env.RESULTS / "purchase"
KS = (2.0, 5.0, 10.0, 20.0, 50.0)
C_REF = 0.05


def build(hours, k):
    P, years, counts, pop, _ = annual.planner(stockflow_env.sd("stationary", buy_k=k), hours / annual.THETA)
    return P, np.asarray(years), pop


def bought(P, res, pop, years, last=2069):
    e = res["trace"]["e"]
    w = years <= last
    return float(np.sum(e[w]) * annual.THETA * pop / 1e6), float(np.sum(e) * annual.THETA * pop / 1e6)


def spending(P, res):
    tr = res["trace"]
    if P.buy is None:
        return 0.0
    return float(np.sum(res["lam"] * P.s * tr["F_L"] * P.buy * tr["e"]))


def cell(task):
    hours, k = task
    t0 = time.time()
    P0, years, pop = build(hours, k)
    P1, _, _ = build(20.0, k)
    logs, R = [], {}
    for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
        res, row = solve_logged(P, C_REF if rec else 0.0, rec, f"c2.2|{hours:g}|k={k:g}|{name}", "purchase", "annual/stockflow+purchase")
        logs.append(row)
        R[name] = res
    W = float(np.sum(P0.weight))
    ce = lambda d: 100 * np.expm1(d / W)
    G, D, G1 = R["Va0"]["lo"] - R["V00"]["lo"], R["V01"]["lo"] - R["V00"]["lo"], R["Va1"]["lo"] - R["V01"]["lo"]
    Da = R["Va1"]["lo"] - R["Va0"]["lo"]
    dual, primal = P0.cutoff(R["V00"]["grad0"], R["V00"]["lam"])
    bis, n = bisect_records(P0, start=dual)
    s0, sa = spending(P0, R["V00"]), spending(P0, R["Va0"])
    s0_20, sa_20 = spending(P1, R["V01"]), spending(P1, R["Va1"])
    b0, ba = bought(P0, R["V00"], pop, years), bought(P0, R["Va0"], pop, years)
    out = dict(hours=hours, k=k, cstar=dual, cstar_primal=primal, cstar_months=180 * dual, bisection=bis, bisection_months=180 * bis,
               gap_lp_bisection=abs(bis - dual), G=ce(G), cost_no_records=ce(D), cost_records=ce(Da),
               spending_no_records=ce(s0 - s0_20), spending_records=ce(sa - sa_20),
               remaining_loss_no_records=ce(D - (s0 - s0_20)), remaining_loss_records=ce(Da - (sa - sa_20)),
               records_cut_pct=100 * (G - G1) / D if D > 1e-12 else np.nan, G_at_20=ce(G1),
               hours_bought_2069_no_records_millions=b0[0], hours_bought_2299_no_records_millions=b0[1],
               hours_bought_2069_records_millions=ba[0], hours_bought_2299_records_millions=ba[1],
               years_buying_no_records=_ranges(years[R["V00"]["trace"]["e"] > 1e-9]), years_buying_records=_ranges(years[R["Va0"]["trace"]["e"] > 1e-9]),
               records_made=_ranges(years[R["Va0"]["trace"]["r"] > 1e-6]),
               mastery_no=100 * float(np.mean((R["V00"]["trace"]["q"] / P0.cover)[years <= 2069])),
               mastery_rec=100 * float(np.mean((R["Va0"]["trace"]["q"] / P0.cover)[years <= 2069])),
               untaught_2025_2069_no_records_thousands=float(np.sum(R["V00"]["trace"]["untaught"][years <= 2069]) * pop / 1e3),
               status="|".join(R[x]["status"] for x in R), scs_gap_rel_max=max(float(r.get("gap_rel", np.nan)) for r in logs),
               certified_width_max=max(R[x]["hi"] - R[x]["lo"] for x in R), weight=W, seconds=time.time() - t0)
    return out, logs


def _ranges(ys):
    ys = sorted(int(y) for y in ys)
    if not ys:
        return "none"
    out, a, b = [], ys[0], ys[0]
    for y in ys[1:]:
        if y == b + 1:
            b = y
        else:
            out.append((a, b))
            a = b = y
    out.append((a, b))
    return ", ".join(f"{x}-{y}" if x != y else f"{x}" for x, y in out)


def lp_cutoff(hours, k):
    P, _, _ = build(hours, k)
    b = P.solve(0.0, False)
    return P.cutoff(b["grad0"], b["lam"])[0]


def kstar(task):
    hours, cost = task
    lo, hi = 0.5, 50.0
    assert lp_cutoff(hours, hi) > cost
    if lp_cutoff(hours, lo) > cost:
        return dict(hours=hours, cost=cost, kstar=lo, note="pays at the lowest price allowed (k = xi)")
    while hi - lo > 1e-3:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if lp_cutoff(hours, mid) > cost else (mid, hi)
    return dict(hours=hours, cost=cost, cost_months=180 * cost, kstar=0.5 * (lo + hi), kstar_if_on_top_of_xi=0.5 * (lo + hi) - 0.5, note="bisection on k to 1e-3")


def dispatch(task):
    return ("cell", cell(task[1:])) if task[0] == "cell" else ("kstar", (kstar(task[1:]), []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    A = ap.parse_args()
    stockflow_env.keep_awake()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = [("cell", h, k) for h in (12.0, 13.0) for k in (0.0,) + KS] + [("kstar", h, C_REF) for h in (12.0, 13.0)]
    with ProcessPoolExecutor(max_workers=A.workers) as ex:
        res = list(ex.map(dispatch, tasks))
    cells = pd.DataFrame([r for kind, (r, _) in res if kind == "cell"]).sort_values(["hours", "k"])
    logs = [x for kind, (_, lg) in res if kind == "cell" for x in lg]
    ks = pd.DataFrame([r for kind, (r, _) in res if kind == "kstar"])
    cells.to_csv(OUT / "cells.csv", index=False)
    ks.to_csv(OUT / "kstar.csv", index=False)
    write_csv(OUT / "solver_log.csv", logs, LOG_FIELDS)
    pd.set_option("display.width", 250)
    print(cells.drop(columns=["weight"]).T.to_string())
    print(ks.to_string())
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
