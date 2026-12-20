"""The annual planner of a design: construction, the cutoff from the multiplier linear program and by bisection,
price brackets for an added mentor hour, and the yearly paths of a solution.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import asdict, replace

import numpy as np

from common import (BRACKET, CUT_TOL, GAIN_TOL, G_REC_TOL, REC_TOL, bisect, solve_logged)
import annual
from annual import THETA, ce, interval

BIND_TOL = 1e-9
DECISION_TOL = 1e-8
TIGHT_TOL = dict(tol_gap_abs=1e-13, tol_feas=1e-13, tol_gap_rel=1e-13, max_iter=2000)


def _solve_tight(P, c):
    old = P.tol
    P.tol = TIGHT_TOL
    try:
        return P.solve(c, True)
    finally:
        P.tol = old


def build(design, hours):
    P, years, counts, pop, demand = annual.planner(design, hours / THETA)
    return P, years, pop


def cutoff_full(P, base, label):
    T = P.t
    grad0 = P.gradients(base["lam"], base["trace"]["F_L"])[1]
    t0 = time.time()
    dual, primal = P.cutoff(grad0, base["lam"])
    out = dict(label=label, lp_dual=dual, lp_primal=primal, lp_seconds=time.time() - t0)
    ref = P.solve(max(10.0, 10 * dual), True)
    W0 = max(base["lo"], ref["lo"])
    out["base_lo_shortfall"] = W0 - base["lo"]
    memo, blog = {}, []
    sf = getattr(P, "law", "capacity") == "stockflow"

    def found(r):
        return bool((np.asarray(r)[:T - 1] > G_REC_TOL).any())

    def g(c):
        if c not in memo:
            s = P.solve(c, True)
            rec = np.asarray(s["raw"]["r"])
            info = dict(c=c, status=s["status"], width=s["hi"] - s["lo"], rel_width=(s["hi"] - s["lo"]) / abs(s["lo"]),
                        max_r=float(np.max(rec[:T - 1])), records=found(rec), decided_by="CLARABEL", flag="")
            if sf and not (s["status"] == "optimal" and s["hi"] - s["lo"] <= DECISION_TOL):
                t = _solve_tight(P, c)
                rec = np.asarray(t["raw"]["r"])
                info.update(tight_status=t["status"], tight_width=t["hi"] - t["lo"], tight_max_r=float(np.max(rec[:T - 1])),
                            records=found(rec), decided_by="CLARABEL, tighter tolerances")
                if not (t["status"] == "optimal" and t["hi"] - t["lo"] <= DECISION_TOL):
                    try:
                        q = P.solve(c, True, solver="SCS")
                        rq = np.asarray(q["raw"]["r"])
                        info.update(scs_status=q["status"], scs_width=q["hi"] - q["lo"], scs_max_r=float(np.max(rq[:T - 1])),
                                    scs_records=found(rq))
                        agree = found(rq) == found(rec)
                        info.update(records=found(rec) and found(rq), decided_by="CLARABEL and SCS (records only if both)",
                                    flag="CLARABEL inaccurate; SCS agrees" if agree else "CLARABEL inaccurate; SCS disagrees, records only if both")
                        if not found(rq):
                            rec = rq
                    except Exception as exc:
                        info.update(scs_status=f"no certified bounds: {exc!r}"[:160],
                                    flag="UNSAFE: CLARABEL inaccurate after the tighter re-solve, SCS without certified bounds; CLARABEL decides")
            blog.append(info)
            memo[c] = (rec, s["lo"])
        return memo[c]
    if sf:
        test = lambda c: bool((g(c)[0][:T - 1] > G_REC_TOL).any())
    else:
        test = lambda c: bool((g(c)[0][:T - 1] > G_REC_TOL).any()) and g(c)[1] - W0 > GAIN_TOL
    out["bisection"], out["bisection_solves"] = bisect(test, tol=CUT_TOL)
    out["bisection_log"] = blog
    out["bisection_flags"] = sum(1 for b in blog if b["flag"])
    out["bisection_unsafe"] = sum(1 for b in blog if b["flag"].startswith("UNSAFE"))
    eps = max(BRACKET * dual, CUT_TOL)
    out.update(bracket_eps=eps, below_gain=None, below_max_record=None, below_certified_gain=None)
    if dual > eps:
        s = P.solve(dual - eps, True)
        out.update(below_gain=s["lo"] - W0, below_max_record=float(np.max(s["raw"]["r"][:T - 1])),
                   below_certified_gain=s["lo"] - base["hi"])
    s = P.solve(dual + eps, True)
    out.update(above_max_record=float(np.max(s["raw"]["r"][:T - 1])), above_gain=s["lo"] - W0)
    out["bracket_ok"] = bool((out["below_gain"] is None or (out["below_gain"] > GAIN_TOL and out["below_max_record"] > G_REC_TOL))
                             and out["above_max_record"] < REC_TOL and out["above_gain"] <= GAIN_TOL)
    return out


def path_rows(P, res, years, pop, hours, records, meta):
    tr = res["trace"]
    m, a, phi = P.m, P.a, P.phi
    sf = getattr(P, "law", "capacity") == "stockflow"
    used = tr["capacity_used"] if sf else m * tr["u"] + a * tr["r"] + phi * m * tr["v"]
    knowledge_slack = (m * (tr["U"] - tr["r"]) - tr["y"]) if sf else tr["U"] - tr["u"] - tr["r"]
    rows = []
    for j, y in enumerate(years):
        rows.append(dict(**meta, records_allowed=records, year=int(y), W=P.W[j], Q=P.cover[j], mu=m[j], E=P.E[j],
                         U=tr["U"][j], R=tr["R"][j], u=tr["u"][j], r=tr["r"][j], v=tr["v"][j], q=tr["q"][j],
                         nu_next=P.nu[j],
                         mastery_pct_Q=100 * tr["q"][j] / P.cover[j], mastery_pct_W=100 * tr["q"][j] / P.W[j],
                         records_positions=tr["r"][j] * pop,
                         teaching_hours=(tr["y"][j] if sf else m[j] * tr["u"][j]) * THETA * pop, preparation_hours=a * tr["r"][j] * THETA * pop,
                         help_hours=phi * m[j] * tr["v"][j] * THETA * pop, available_hours=P.E[j] * THETA * pop,
                         rent_goods_per_lesson=tr["rent"][j],
                         knowledge_at_risk=tr["U"][j] - P.E[j] / m[j],
                         requirement_hours_per_mentor=hours * m[j] * P.cover[j] / P.E[j],
                         mentor_binds=bool(P.E[j] - used[j] < BIND_TOL) if not sf else bool(P.E[j] + tr["e"][j] - used[j] < BIND_TOL),
                         knowledge_binds=bool(knowledge_slack[j] < BIND_TOL),
                         greedy_mentor_short=bool(P.E[j] < m[j] * min(tr["U"][j], P.cover[j]) - 1e-12),
                         output=tr["output"][j], consumption=tr["C"][j],
                         **(dict(lessons=tr["y"][j], untaught=tr["untaught"][j], purchased_lessons=tr["e"][j]) if sf else {})))
    return rows


def schedule_job(task):
    key, design, hours, phase, files, with_paths = task
    try:
        P, years, pop = build(design, hours)
        tag = f"{key}"
        base, row0 = solve_logged(P, 0.0, False, f"{tag}|no records", phase, "annual/general")
        rec, row1 = solve_logged(P, design.c, True, f"{tag}|records at c={design.c:g}", phase, "annual/general")
        out = dict(key=key, design=asdict(design), hours=hours, T=P.t, first_year=int(years[0]), last_year=int(years[-1]),
                   weight=float(np.sum(P.weight)), pop=pop,
                   V0_lo=base["lo"], V0_hi=base["hi"], Va_lo=rec["lo"], Va_hi=rec["hi"],
                   records_total=float(np.sum(rec["trace"]["r"])), status0=base["status"], status1=rec["status"])
        out["cut"] = cutoff_full(P, base, f"{tag}|thR/theta={P.a:g}")
        if files:
            out["files"] = {}
            for a in files:
                Pa = P.with_records(a=a)
                out["files"][a] = cutoff_full(Pa, base, f"{tag}|thR/theta={a:g}")
        meta = dict(key=str(key), hours=hours)
        out["paths"] = (path_rows(P, base, years, pop, hours, False, meta) + path_rows(P, rec, years, pop, hours, True, meta)
                        if with_paths else [])
        return key, out, [row0, row1]
    except Exception as exc:
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def price_job(task):
    key, design, lo_hours, hi_hours, phase = task
    try:
        low, _, _ = build(design, lo_hours)
        high, years, pop = build(design, hi_hours)
        base = low.solve(0, False)
        recorded = low.solve(design.c, True)
        extra = (high.E - low.E) * THETA
        ordinary = high.s * high.W ** .6 * (high.K0 * high.beta ** np.arange(high.t)) ** .4 / .6
        max_safe = .95 * min(ordinary / extra)
        out, logs = dict(key=key, lo_hours=lo_hours, hi_hours=hi_hours), []
        for records, at_low in ((False, base), (True, recorded)):
            def solve(rate):
                return high.solve(design.c if records else 0, records, extra * rate)

            def gains(rate):
                return interval(solve(rate), at_low)
            left, right = 0., min(.005, max_safe)
            initial, right_result = gains(left), gains(right)
            status = "bracketed"
            if initial[0] <= 0:
                status = "zero or unresolved at no charge"
            elif right_result[1] >= 0:
                status = "upper price unresolved inside feasible search"
            if right_result[1] < 0:
                while right - left > 1e-8:
                    mid = (right + left) / 2
                    lo, hi = gains(mid)
                    if lo > 0:
                        left = mid
                    elif hi < 0:
                        right = mid
                    else:
                        break
            tag = "records" if records else "no_records"
            for side, rate in (("lower", left), ("upper", right)):
                _, row = solve_logged(high, design.c if records else 0, records, f"{key}|price {tag} {side}", phase,
                                      "annual/general", supply_bill=extra * rate)
                logs.append(row)
            out[tag] = dict(lower=left, upper=right if right_result[1] < 0 else np.nan, status=status,
                            lower_gain_bound=gains(left)[0], upper_gain_bound=gains(right)[1],
                            extra_hours_first_year=extra[0] * pop, extra_hours_total=float(extra.sum() * pop))
        out["fall_low"] = 1 - out["records"]["upper"] / out["no_records"]["lower"] if out["no_records"]["lower"] > 0 else np.nan
        out["fall_high"] = 1 - out["records"]["lower"] / out["no_records"]["upper"] if out["no_records"]["upper"] > 0 else np.nan
        return key, out, logs
    except Exception as exc:
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def dispatch(task):
    return price_job(task[1:]) if task[0] == "price" else schedule_job(task[1:])


def run_pool(tasks, workers, label=""):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out, log, t0 = {}, [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(dispatch, t) for t in tasks]
        for f in as_completed(futs):
            key, res, rows = f.result()
            if "error" in res:
                raise RuntimeError(f"job {key} failed: {res['error']}\n{res.get('tb', '')}")
            out[key] = res
            log.extend(rows)
    print(f"{label}: {len(tasks)} jobs in {time.time() - t0:.0f}s on {workers} workers", flush=True)
    return out, log


def gains_from(x, y, weight):
    d = x["lo"] - y["lo"]
    lo, hi = x["lo"] - y["hi"], x["hi"] - y["lo"]
    return dict(value=d, lo=lo, hi=hi, ce=ce(d, weight), ce_lo=ce(lo, weight), ce_hi=ce(hi, weight), resolved=lo > 0)


__all__ = ["schedule_job", "price_job", "dispatch", "run_pool", "gains_from", "replace"]
