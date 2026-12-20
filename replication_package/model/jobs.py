"""Jobs for the process pools: build the planner of a design at given hours, solve the four economies of a cell, price
an added hour, and express welfare differences in permanent consumption.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import asdict

import numpy as np

from common import solve_logged
import annual
from annual import THETA
import annual_design as an
from annual_design import cutoff_full, build

WINDOW = 2069


def summaries(P, res, years, pop, step):
    tr = res["trace"]
    yrs = np.asarray(years)
    w = yrs <= WINDOW
    sf = getattr(P, "law", "capacity") == "stockflow"
    used = tr["capacity_used"] if sf else P.m * tr["u"] + P.a * tr["r"] + P.phi * P.m * tr["v"]
    return dict(mastery_Q_window=float(np.mean(tr["q"][w] / P.cover[w]) * 100),
                mastery_W_window=float(np.mean(tr["q"][w] / P.W[w]) * 100),
                mastery_Q_all=float(np.mean(tr["q"] / P.cover) * 100), mastery_W_all=float(np.mean(tr["q"] / P.W) * 100),
                output_window=float(np.mean(tr["output"][w]) / step), output_all=float(np.mean(tr["output"]) / step),
                consumption_window=float(np.mean(tr["C"][w]) / step), consumption_all=float(np.mean(tr["C"]) / step),
                q_W_first=float(tr["q"][0] / P.W[0]) * 100, records_total_thousand=float(np.sum(tr["r"]) * pop / 1e3),
                direct_hours_first=float((tr["y"][0] if sf else P.m[0] * tr["u"][0]) * THETA * pop), prep_hours_first=float(P.a * tr["r"][0] * THETA * pop),
                help_hours_first=float(P.phi * P.m[0] * tr["v"][0] * THETA * pop),
                available_hours_first=float(P.E[0] * THETA * pop), used_hours_first=float(used[0] * THETA * pop),
                operating_surplus_first=float(tr["net_position_margin"][0] / step),
                ordinary_marginal_output_first=float(P.s * tr["F_L"][0] / step))


def pair_job(task):
    key, design, hE, hE1, opts = task
    phase = opts.get("phase", "")
    try:
        P0, years, pop = build(design, hE)
        P1, _, _ = build(design, hE1)
        logs, R = [], {}
        for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
            res, row = solve_logged(P, design.c if rec else 0.0, rec, f"{key}|{name}", phase, "annual/general")
            logs.append(row)
            R[name] = res
        out = dict(key=key, design=asdict(design), T=P0.t, weight=float(np.sum(P0.weight)), pop=pop,
                   first_year=int(years[0]), last_year=int(years[-1]) + design.step - 1)
        for name, res in R.items():
            out[name] = dict(lo=res["lo"], hi=res["hi"], obj=res["obj"], status=res["status"],
                             scs_obj=next(r.get("second_objective") for r in logs if r["problem"].endswith("|" + name)))
            out[name].update(summaries(P0 if name.endswith("0") else P1, res, years, pop, design.step))
        if opts.get("cut", True):
            if opts.get("bisection", True):
                out["cut"] = cutoff_full(P0, R["V00"], f"{key}|c*")
            else:
                g = P0.gradients(R["V00"]["lam"], R["V00"]["trace"]["F_L"])[1]
                d, p = P0.cutoff(g, R["V00"]["lam"])
                out["cut"] = dict(lp_dual=d, lp_primal=p)
        if opts.get("paths"):
            meta = dict(key=str(key))
            out["paths"] = []
            for name, P in (("V00", P0), ("Va0", P0), ("V01", P1), ("Va1", P1)):
                for row in an.path_rows(P, R[name], years, pop, np.nan, name.startswith("Va"), meta):
                    row["economy"] = name
                    out["paths"].append(row)
        return key, out, logs
    except Exception as exc:
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def market_job(task):
    key, design, hours, sigmas, opts = task
    phase = opts.get("phase", "")
    try:
        P, years, pop = build(design, hours)
        logs = []
        b0, r0 = solve_logged(P, 0.0, False, f"{key}|no records", phase, "annual/general")
        pl, r1 = solve_logged(P, design.c, True, f"{key}|planner c={design.c:g}", phase, "annual/general")
        logs += [r0, r1]
        out = dict(key=key, a=design.a, c=design.c, hours=hours, weight=float(np.sum(P.weight)), V0=dict(lo=b0["lo"], hi=b0["hi"]),
                   Va=dict(lo=pl["lo"], hi=pl["hi"]), rec_planner=float(np.sum(pl["trace"]["r"])),
                   outlay_planner=float(design.c * np.dot(pl["lam"], pl["trace"]["r"])),
                   rec_planner_years=[int(y) for y, x in zip(years, pl["trace"]["r"]) if x > 1e-6])
        out["cut"] = cutoff_full(P, b0, f"{key}|c*") if opts.get("bisection", True) else dict(
            zip(("lp_dual", "lp_primal"), P.cutoff(P.gradients(b0["lam"], b0["trace"]["F_L"])[1], b0["lam"])))
        out["market"] = {}
        for s in sigmas:
            rp = P.solve(design.c / s, True)
            mk, r2 = solve_logged(P, design.c, True, f"{key}|market sigma={s:g}", phase, "annual/general",
                                  fix_r=rp["raw"]["r"])
            logs.append(r2)
            out["market"][s] = dict(lo=mk["lo"], hi=mk["hi"], rec=float(np.sum(mk["trace"]["r"])),
                                    outlay=float(design.c * np.dot(mk["lam"], mk["trace"]["r"])))
        if opts.get("extensions"):
            for tag, h in opts["extensions"].items():
                Pe, _, _ = build(design, h)
                e0, x0 = solve_logged(Pe, 0.0, False, f"{key}|{tag} no records", phase, "annual/general")
                ea, x1 = solve_logged(Pe, design.c, True, f"{key}|{tag} planner", phase, "annual/general")
                logs += [x0, x1]
                out[tag] = dict(V0=dict(lo=e0["lo"], hi=e0["hi"]), Va=dict(lo=ea["lo"], hi=ea["hi"]))
                for s in opts.get("ext_sigmas", (0.5,)):
                    rp = Pe.solve(design.c / s, True)
                    em, x2 = solve_logged(Pe, design.c, True, f"{key}|{tag} market sigma={s:g}", phase, "annual/general",
                                          fix_r=rp["raw"]["r"])
                    logs.append(x2)
                    out[tag][f"market_{s:g}"] = dict(lo=em["lo"], hi=em["hi"])
        return key, out, logs
    except Exception as exc:
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def cut_job(task):
    key, kind, econ, a, lam, opts = task
    try:
        if kind == "annual":
            design, hours = econ
            P, _, _ = build(design, hours)
        else:
            import relay
            P = relay.relay_planner(econ, b=0.0, lam=1.0, partial_access="pool")
        base = P.solve(0.0, False)
        Pa = P.with_records(a=a, lam=lam)
        out = dict(key=key, a=a, lam=lam)
        if opts.get("bisection", True):
            out["cut"] = cutoff_full(Pa, base, f"{key}")
        else:
            g = Pa.gradients(base["lam"], base["trace"]["F_L"])[1]
            out["cut"] = dict(zip(("lp_dual", "lp_primal"), Pa.cutoff(g, base["lam"])))
        return key, out, []
    except Exception as exc:
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def partial_job(task):
    key, design, hours, opts = task
    phase = opts.get("phase", "")
    try:
        P, years, pop = build(design, hours)
        b0, r0 = solve_logged(P, 0.0, False, f"{key}|no records", phase, "annual/general")
        pl, r1 = solve_logged(P, design.c, True, f"{key}|records c={design.c:g}", phase, "annual/general")
        t = P.t
        tr = pl["trace"]
        rows = P.rows["access"] if getattr(P, "law", "capacity") == "stockflow" else slice(t, 2 * t)
        acc_dual = pl["cap_duals"][rows] / pl["lam"]
        if P.access == "previous_cohort":
            slack = np.r_[P.R0 + tr["r"][0], P.sR * tr["v"][:-1] + tr["r"][1:]] - tr["v"]
        else:
            slack = tr["R"] + tr["r"] - tr["v"]
        out = dict(key=key, weight=float(np.sum(P.weight)), V0=dict(lo=b0["lo"], hi=b0["hi"]), Va=dict(lo=pl["lo"], hi=pl["hi"]),
                   records_total_thousand=float(np.sum(tr["r"]) * pop / 1e3),
                   access_binding_years=[int(y) for y, s_, v in zip(years, slack, tr["v"]) if s_ < 1e-9 and v > 1e-9],
                   access_dual_max=float(np.max(acc_dual)), access_dual_years=[int(y) for y, d in zip(years, acc_dual) if d > 1e-6],
                   access_dual_by_year={int(y): float(d) for y, d in zip(years, acc_dual) if d > 1e-6},
                   help_hours_total_millions=float(np.sum(P.phi * P.m * tr["v"]) * THETA * pop / 1e6))
        out["cut"] = cutoff_full(P, b0, f"{key}|c*")
        return key, out, [r0, r1]
    except Exception as exc:
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


KINDS = dict(pair=pair_job, market=market_job, cut=cut_job, partial=partial_job, price=an.price_job)


def dispatch(task):
    return KINDS[task[0]](task[1:])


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


def gain(x, y, weight):
    return an.gains_from(x, y, weight)
