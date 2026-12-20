"""The generational relay (every position changes hands at every date) as a special case of the general model.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT / "model"))
from gmodel import Planner, RELAY_TOL

REC_TOL = 1e-5
GAIN_TOL = 1e-10
H_REL_TOL = 1e-3


def relay_planner(e, b=0.0, lam=1.0, partial_access="pool"):
    if e.m2 is not None or e.quality or e.reversible or e.terminal != "abandon":
        raise NotImplementedError("M2 pool, records that teach worse, reversible capital and liquidation "
                                  "are relay-only extensions that the general model does not contain")
    if e.H != 1.0 or e.k != 1.0:
        raise NotImplementedError("H and k are normalized to one in the general model")
    N = np.asarray(e.N, float)
    T = len(N)
    extra = None if e.goods_extra is None else np.asarray(e.goods_extra, float)
    return Planner(N, e.mentor_capacity() / e.theta, e.K1(), np.ones(T), a=e.theta_R / e.theta, beta=e.beta,
                   cover=N, lam=lam, dK=0.0, dH=0.0, dR=e.delta_R, b=b, nu=np.zeros(T), U0=e.Q0, R0=0.0,
                   partial_access=partial_access, s=1.0, kd=1 - e.zeta, p=e.p, tau=e.tau, g=e.g, ell=e.ell,
                   k=0.0, xibar=e.xi * e.theta, alpha=e.alpha, extra=extra, tol=RELAY_TOL)


def solve(e, records=True, fix_r=None, b=0.0, lam=1.0, partial_access="pool"):
    P = relay_planner(e, b, lam, partial_access)
    res = P.solve(e.c if (records or fix_r is not None) else 0.0, records, fix_r=fix_r)
    tr = res["trace"]
    N = np.asarray(e.N, float)
    sh = e.p * tr["z"] / (e.p * tr["z"] + tr["F"])
    r_raw = res["raw"]["r"] if (records or fix_r is not None) else np.zeros(len(N))
    return dict(W=res["lo"], W_hi=res["hi"], W_obj=res["obj"], status=res["status"], r=r_raw, r_rec=tr["r"],
                u=tr["u"], v=tr["v"], q=tr["q"], z=tr["z"], C=tr["C"], L=tr["L"], F=tr["F"], K=tr["K"],
                share=float(np.mean(sh)), share6=float(np.mean(sh[:6])),
                disc=float(np.sum(e.beta ** np.arange(len(N)) * N)))


def market(e, c, sigma, **kw):
    from mentoring_model import replace
    rp = solve(replace(e, c=c / sigma), **kw)["r"]
    return solve(replace(e, c=c), fix_r=rp, **kw)


def ce_gain(Wa, W0, disc):
    return 100 * (np.exp((Wa - W0) / disc) - 1)


def cutoff_bisect(e, hi=3.0, tol=1e-5, rec_tol=REC_TOL, **kw):
    from mentoring_model import replace
    has = lambda c: solve(replace(e, c=c), **kw)["r"].sum() > rec_tol
    if not has(0.0):
        return 0.0
    while has(hi):
        hi *= 2
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if has(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def records_count(s, W0, last):
    return bool((np.asarray(s["r"])[:last] > REC_TOL).any()) and s["W"] - W0 > GAIN_TOL


def cut_robust(e, tol, interior=False, **kw):
    from mentoring_model import replace
    W0 = solve(e, records=False, **kw)["W"]
    last = e.T - 3 if interior else e.T - 1
    has = lambda c: records_count(solve(replace(e, c=c), **kw), W0, last)
    if not has(0.0):
        return 0.0
    hi = 3.0
    while has(hi):
        hi *= 2
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if has(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def dR_halflife(h):
    return 0.0 if math.isinf(h) else 1 - 0.5 ** (15 / h)


def hstar_bracket(e0, cost, lo, hi, W0, rel=H_REL_TOL, **kw):
    from mentoring_model import replace
    last = e0.T - 1

    def test(h):
        return records_count(solve(replace(e0, delta_R=dR_halflife(h), c=cost), **kw), W0, last)
    n = 0
    while test(lo):
        n += 1
        hi, lo = lo, lo / 2
        if lo < 1e-3:
            return dict(h=lo, lo=lo, hi=hi, solves=n, note="below 0.001 years")
    n += 1
    while not test(hi):
        n += 1
        lo, hi = hi, hi * 2
        if hi > 1e7:
            return dict(h=math.inf, lo=lo, hi=math.inf, solves=n, note="no finite half-life up to 1e7 years")
    n += 1
    while hi / lo > 1 + rel:
        mid = math.sqrt(lo * hi)
        n += 1
        lo, hi = (lo, mid) if test(mid) else (mid, hi)
    return dict(h=math.sqrt(lo * hi), lo=lo, hi=hi, solves=n, note="")


def job(task):
    key, kind, args, kw = task
    try:
        if kind == "solve":
            e, records = args
            s = solve(e, records=records, **kw)
            out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
        elif kind == "old":
            from mentoring_model import solve_one
            e, records = args
            s = solve_one(e, records=records)
            out = dict(W=s["W"], r=s["r"].tolist(), share6=s["share6"], disc=s["disc"])
        elif kind == "mkt":
            e, c, sigma = args
            s = market(e, c, sigma, **kw)
            out = dict(W=s["W"], r=s["r"].tolist(), disc=s["disc"])
        elif kind == "oldmkt":
            from mentoring_model import solve_one, replace
            e, c, sigma = args
            rp = solve_one(replace(e, c=c / sigma))["r"]
            s = solve_one(replace(e, c=c), fix_r=rp)
            out = dict(W=s["W"], r=s["r"].tolist())
        elif kind == "cut":
            e, tol = args
            out = dict(cut=cutoff_bisect(e, tol=tol, **kw))
        elif kind == "cutr":
            e, tol = args
            out = dict(cut=cut_robust(e, tol, **kw))
        elif kind == "hstar":
            e0, cost, lo, hi, W0 = args
            out = hstar_bracket(e0, cost, lo, hi, W0, **kw)
        else:
            raise ValueError(kind)
        return key, out
    except Exception as exc:
        import traceback
        return key, dict(error=repr(exc), tb=traceback.format_exc())


def run_pool(tasks, workers=None, label=""):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import time
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    out, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, t) for t in tasks]
        for f in as_completed(futs):
            key, res = f.result()
            if "error" in res:
                raise RuntimeError(f"job {key} failed: {res['error']}\n{res.get('tb', '')}")
            out[key] = res
    print(f"{label}: {len(tasks)} jobs in {time.time() - t0:.0f}s on {workers} workers", flush=True)
    return out
