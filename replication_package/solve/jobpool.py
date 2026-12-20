"""Process pool, solver-log writer, and builders of the extended planner used by the computations of this folder.
"""
from __future__ import annotations

import os
import time
import traceback

import bench
from bench import np, replace
from bench import jobs, an, ce, solve_logged, LOG_FIELDS, write_csv, THETA
from xplanner import XP
from gmodel import Planner

LOG = []


def xbuild(design, hours, U0_share=1.0, lam=None, a=None, **opts):
    P, years, pop = an.build(design, hours)
    types = [dict(E=P.E, cover=P.cover, U0=P.U0 * U0_share, nu=P.nu)]
    X = XP(P, types, lam=lam, a=a, **opts)
    X.nu = P.nu
    return X, np.asarray(years), pop, P


def vdict(res):
    return dict(lo=res["lo"], hi=res["hi"], obj=res["obj"], status=res["status"])


def gain(x, y, W):
    return jobs.gain(x, y, W)


def first_years(X, b, years):
    E, m, cov = X.E, getattr(X, "taught", X.m), X.cover
    req = [int(y) for y, e, mm, c in zip(years, E, m, cov) if e < mm * c - 1e-12]
    priced = [int(y) for y, p in zip(years, b["trace"]["rent"]) if p > 1e-3]
    return (req[0] if req else None), (priced[0] if priced else None)


def mean_mastery(X, res, years):
    w = years <= jobs.WINDOW
    return float(np.mean(res["trace"]["q"][w] / X.cover[w]) * 100)


def record_years(res, years, pop=None, thr=1e-6):
    r = res["trace"]["r"]
    yrs = [int(y) for y, x in zip(years, r) if x > thr]
    return (f"{yrs[0]}-{yrs[-1]}" if yrs else "none"), yrs


def econ_pair(design, hE, hE1, *, U0_share=1.0, c=0.05, cut=True, bisection=False, scs=False, label="", phase="",
              upkeep=0.0, trained=False, upkeep_mode="lapse", lam=None, a=None, extra=None, xp=None):
    logs = []
    kw = dict(U0_share=U0_share, upkeep=upkeep, trained=trained, upkeep_mode=upkeep_mode, lam=lam, a=a)
    X0, years, pop, P = xbuild(design, hE, **kw)
    X1, _, _, _ = xbuild(design, hE1, **kw)
    out, res = {}, {}
    for name, X, rec in (("V00", X0, False), ("Va0", X0, True), ("V01", X1, False), ("Va1", X1, True)):
        r, row = solve_logged(X, c if rec else 0.0, rec, f"{label}|{name}", phase, "annual/xp", scs=scs)
        logs.append(row)
        res[name] = r
    W = float(np.sum(X0.weight))
    V = {k: dict(lo=r["lo"], hi=r["hi"]) for k, r in res.items()}
    D, G0, G1, R = (gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
    scs_obj = {k: next((l.get("second_objective") for l in logs if l["problem"].endswith("|" + k)), None) for k in res}
    if all(isinstance(v, float) for v in scs_obj.values()):
        o = {k: res[k]["obj"] for k in res}
        ident = abs((scs_obj["Va1"] - scs_obj["Va0"]) - ((o["V01"] - o["V00"]) - (o["Va0"] - o["V00"]) + (o["Va1"] - o["V01"])))
    else:
        ident = np.nan
    b = res["V00"]
    on_req, on_pri = first_years(X0, b, years)
    row = dict(label=label, hours=hE, hours1=hE1, c=c, weight=W, onset_requirement=on_req, onset_priced=on_pri,
               G=G0["ce"], D=D["ce"], R=R["ce"], G1=G1["ce"], G_value=G0["value"], D_value=D["value"], G1_value=G1["value"],
               share=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-12 else np.nan,
               identity_cross_solver=ident, mastery_no=mean_mastery(X0, b, years), mastery_rec=mean_mastery(X0, res["Va0"], years),
               records_total=float(np.sum(res["Va0"]["trace"]["r"]) * pop / 1e3),
               record_years=record_years(res["Va0"], years)[0],
               status="|".join(res[k]["status"] for k in res),
               solve_gap_max=float(max(r["hi"] - r["lo"] for r in res.values())),
               scs_gap_rel_max=max([l["gap_rel"] for l in logs if isinstance(l.get("gap_rel"), float)], default=np.nan),
               flags="; ".join(sorted({l["flag"] for l in logs if l.get("flag")})))
    for nm, r in (("mastery2040_no", res["V00"]), ("mastery2070_no", res["V00"]), ("mastery2040_rec", res["Va0"]), ("mastery2070_rec", res["Va0"])):
        y = int(nm[7:11])
        if y <= years[-1]:
            j = int(np.where(years == y)[0][0])
            row[nm] = float(100 * r["trace"]["q"][j] / X0.cover[j])
    if cut:
        g = X0.gradients(b["lam"], b["trace"]["F_L"])[1]
        d, p = X0.cutoff(g, b["lam"])
        row["cstar"] = d
        row["cstar_primal"] = p
        if bisection:
            cf = an.cutoff_full(X0, b, label)
            row.update(cstar_bisection=cf["bisection"], bracket_ok=cf["bracket_ok"], cstar_lp2=cf["lp_dual"])
        row["cstar_months"] = bench.MONTHS * d
    if extra is not None:
        row.update(extra)
    return row, dict(X0=X0, X1=X1, years=years, pop=pop, res=res, P=P, W=W), logs


def _signature(fn):
    import hashlib
    import inspect
    h = hashlib.sha256()
    for f in sorted({str(bench.HERE / x) for x in ("bench.py", "jobpool.py", "xplanner.py", "wedge.py", "pressure.py")} | {inspect.getfile(fn)}):
        h.update(open(f, "rb").read())
    return h.hexdigest()


def pool(fn, tasks, workers, label="", save_every=60):
    import pickle
    import re
    from concurrent.futures import ProcessPoolExecutor, as_completed
    t0, out, log, fails = time.time(), {}, [], []
    path = bench.OUT / "ckpt" / (re.sub(r"[^A-Za-z0-9]+", "_", label or "pool") + ".pkl")
    path.parent.mkdir(parents=True, exist_ok=True)
    sig, done = _signature(fn), {}
    if path.exists():
        old = pickle.load(open(path, "rb"))
        done = old["done"] if old.get("sig") == sig else {}
    todo = [t for t in tasks if repr(t) not in done]
    for t in tasks:
        if repr(t) in done:
            key, res, rows = done[repr(t)]
            out[key] = res
            log.extend(rows)
    if len(todo) < len(tasks):
        print(f"{label}: resuming, {len(tasks) - len(todo)} of {len(tasks)} jobs from the checkpoint", flush=True)

    def save():
        tmp = path.with_suffix(".tmp")
        pickle.dump(dict(sig=sig, done=done), open(tmp, "wb"))
        os.replace(tmp, path)
    last = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(guard, fn, t): t for t in todo}
        for f in as_completed(futs):
            key, res, rows = f.result()
            if isinstance(res, dict) and "error" in res:
                fails.append((key, res))
                continue
            out[key] = res
            log.extend(rows)
            done[repr(futs[f])] = (key, res, rows)
            if time.time() - last > save_every:
                save()
                last = time.time()
    if fails:
        save()
    elif path.exists():
        path.unlink()
    print(f"{label}: {len(tasks)} jobs, {len(fails)} failed, {time.time() - t0:.0f}s on {workers} workers", flush=True)
    for key, res in fails[:5]:
        print("FAILED", key, res["error"], res.get("tb", "")[-1500:], flush=True)
    return out, log, fails


def guard(fn, task):
    try:
        return fn(task)
    except Exception as exc:
        key = task[0] if isinstance(task, tuple) else str(task)[:80]
        return key, dict(error=repr(exc), tb=traceback.format_exc()), []


def save_log(path, log):
    write_csv(path, log, LOG_FIELDS)
