"""The relay planner on the general solver and its cutoffs.
"""
from __future__ import annotations

import math
import time
import traceback

import numpy as np

from common import BRACKET, CUT_TOL, GAIN_TOL, G_REC_TOL, REC_TOL, bisect, solve_logged
import relay
from mentoring_model import replace, solve_one

PHASE = "1a"


def nd_planner(e):
    assert e.delta_R == 0.0 and e.m2 is None, "no_decay relay: records never date; (M2) is not in the general model"
    return relay.relay_planner(e, b=0.0, lam=1.0, partial_access="pool")


def disc(e):
    N = np.asarray(e.N, float)
    return float(np.sum(e.beta ** np.arange(len(N)) * N))


def gsolve(e, records, label, fix_r=None, scs=True):
    P = nd_planner(e)
    c = e.c if (records or fix_r is not None) else 0.0
    a, row = solve_logged(P, c, records, label, PHASE, "relay/general (no_decay)", fix_r=fix_r, scs=scs)
    tr = a["trace"]
    sh = e.p * tr["z"] / (e.p * tr["z"] + tr["F"])
    r_raw = a["raw"]["r"] if (records or fix_r is not None) else np.zeros(P.t)
    out = dict(W=a["lo"], W_hi=a["hi"], obj=a["obj"], r=r_raw.tolist(), share6=float(np.mean(sh[:6])),
               disc=disc(e), lam=a["lam"].tolist())
    return out, row


def direct_logged(e, records, label, fix_r=None):
    t0 = time.time()
    a = solve_one(e, records=records, fix_r=fix_r)
    ta = time.time() - t0
    row = dict(phase=PHASE, problem=label, model="relay/solve_one (M2, not in the general model)", T=e.T, c=e.c,
               records=records, objective=a["W"], lower_bound=a["W"], status=a["status"], runtime_s=ta, flag="")
    t0 = time.time()
    try:
        b = solve_one(e, records=records, fix_r=fix_r, scs=True)
        gap = abs(b["W"] - a["W"])
        row.update(second_solver="SCS", second_objective=b["W"], second_status=b["status"],
                   second_runtime_s=time.time() - t0, gap_abs=gap, gap_rel=gap / max(abs(a["W"]), 1e-12))
    except Exception as exc:
        row.update(second_solver="SCS", second_status=f"failed: {exc!r}"[:200])
    if a["status"] != "optimal":
        ok = isinstance(row.get("gap_rel"), float) and row["gap_rel"] < 1e-6
        row["flag"] = ("optimal_inaccurate; accepted, SCS agrees within 1e-6" if ok else
                       "optimal_inaccurate WITHOUT SCS agreement within 1e-6")
    return dict(W=a["W"], r=np.asarray(a["r"]).tolist(), disc=a["disc"], share6=a["share6"]), row


def cutoffs(e, general=True):
    T = e.T
    out = {}
    memo_g, memo_o = {}, {}
    if general:
        P = nd_planner(e)
        base = P.solve(0.0, False)
        W0 = base["lo"]
        t0 = time.time()
        dual, primal = P.cutoff(base["grad0"], base["lam"])
        out.update(lp_dual=dual, lp_primal=primal, lp_gap=abs(dual - primal) if np.isfinite(primal) else np.nan,
                   lp_seconds=time.time() - t0)

        def g(c):
            if c not in memo_g:
                s = P.solve(c, True)
                memo_g[c] = (np.asarray(s["raw"]["r"]), s["lo"])
            return memo_g[c]
        out["plain"], out["plain_n"] = bisect(lambda c: g(c)[0].sum() > REC_TOL)
        out["gain"], out["gain_n"] = bisect(lambda c: bool((g(c)[0][:T - 1] > G_REC_TOL).any()) and g(c)[1] - W0 > GAIN_TOL)
        eps = max(BRACKET * dual, CUT_TOL)
        out["bracket_eps"] = eps
        out["below_gain"] = out["below_max_record"] = out["below_certified_gain"] = None
        if dual > eps:
            s = P.solve(dual - eps, True)
            out["below_gain"] = s["lo"] - W0
            out["below_max_record"] = float(np.max(s["raw"]["r"][:T - 1]))
            out["below_certified_gain"] = s["lo"] - base["hi"]
        s = P.solve(dual + eps, True)
        out["above_max_record"] = float(np.max(s["raw"]["r"][:T - 1]))
        out["above_gain"] = s["lo"] - W0
        out["bracket_ok"] = bool((out["below_gain"] is None
                                  or (out["below_gain"] > GAIN_TOL and out["below_max_record"] > G_REC_TOL))
                                 and out["above_max_record"] < REC_TOL and out["above_gain"] <= GAIN_TOL)
    else:
        W0 = solve_one(e, records=False)["W"]

    def o(c):
        if c not in memo_o:
            s = solve_one(replace(e, c=c))
            memo_o[c] = (np.asarray(s["r"]), s["W"])
        return memo_o[c]
    out["direct_plain"], out["direct_plain_n"] = bisect(lambda c: o(c)[0].sum() > REC_TOL)
    if not general:
        out["direct_gain"], out["direct_gain_n"] = bisect(lambda c: bool((o(c)[0][:T - 1] > G_REC_TOL).any()) and o(c)[1] - W0 > GAIN_TOL)
    return out


def job(task):
    key, kind, args = task
    try:
        if kind == "solve":
            e, records = args
            res, row = gsolve(e, records, str(key))
            res["W_direct"] = solve_one(e, records=records)["W"]
            return key, res, [row]
        if kind == "mkt":
            e, c, sigma = args
            rp, row1 = gsolve(replace(e, c=c / sigma), True, f"{key}|planner at c/sigma")
            res, row2 = gsolve(replace(e, c=c), True, str(key), fix_r=rp["r"])
            rp_direct = solve_one(replace(e, c=c / sigma))["r"]
            res["W_direct"] = solve_one(replace(e, c=c), fix_r=rp_direct)["W"]
            return key, res, [row1, row2]
        if kind == "direct":
            e, records = args
            res, row = direct_logged(e, records, str(key))
            return key, res, [row]
        if kind == "cut":
            (e,) = args
            return key, cutoffs(e, general=True), []
        if kind == "directcut":
            (e,) = args
            return key, cutoffs(e, general=False), []
        raise ValueError(kind)
    except Exception as exc:
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def run_pool(tasks, workers, label=""):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out, log, t0 = {}, [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, t) for t in tasks]
        for f in as_completed(futs):
            key, res, rows = f.result()
            if "error" in res:
                raise RuntimeError(f"job {key} failed: {res['error']}\n{res.get('tb', '')}")
            out[key] = res
            log.extend(rows)
    print(f"{label}: {len(tasks)} jobs in {time.time() - t0:.0f}s on {workers} workers", flush=True)
    return out, log


def isfinite(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))
