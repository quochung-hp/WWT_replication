"""Environment of the benchmark's batch (BASE_ENV), and helpers shared by its later steps: a refined solve when the certified width
of a solution is too wide, the four solves of a cell pair, and a process pool."""
from __future__ import annotations

import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
BASE_ENV = dict(WWT_LAW="stockflow", WWT_CLOSURE="chosen_noreserve", WWT_OUT="results/benchmark/out", WWT_RUNS_RESULTS="benchmark/runs",
                WWT_STOCKFLOW_RESULTS="benchmark/stockflow", WWT_CELLS_RESULTS="benchmark", WWT_JOINT_SCS="0",
                WWT_SCS_MAX_ITERS="200000", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1")
for _k, _v in BASE_ENV.items():
    os.environ.setdefault(_k, _v)
if str(PKG / "solve") not in sys.path:
    sys.path.insert(0, str(PKG / "solve"))
import closure_env  # noqa: E402,F401

import numpy as np  # noqa: E402

S2 = PKG / "results" / "benchmark" / "extensions"
OUTD = PKG / "results" / "benchmark" / "out"
WIDTH = 1e-8


def backup(path):
    """Steps that extend an earlier step's files rewrite them in place."""
    return Path(path)


def refine(P, c, rec, first, fix_r=None, supply_bill=None):
    """Re-solve with a tighter tolerance and with SCS; keep the best certified lower bound and the tightest upper bound."""
    import annual_design as an
    cands, notes = [first], [f"CLARABEL {first['status']} width {first['hi'] - first['lo']:.1e}"]
    tol = P.tol
    try:
        P.tol = an.TIGHT_TOL
        t = P.solve(c, rec, fix_r=fix_r, supply_bill=supply_bill)
        cands.append(t)
        notes.append(f"tight {t['status']} width {t['hi'] - t['lo']:.1e}")
    except Exception as exc:
        notes.append(f"tight failed {exc!r}"[:80])
    finally:
        P.tol = tol
    q = None
    try:
        q = P.solve(c, rec, fix_r=fix_r, supply_bill=supply_bill, solver="SCS")
        cands.append(q)
        notes.append(f"SCS {q['status']} width {q['hi'] - q['lo']:.1e}")
    except Exception as exc:
        notes.append(f"SCS failed {exc!r}"[:80])
    best = dict(max(cands, key=lambda r: r["lo"]))
    best["hi"] = min(r["hi"] for r in cands)
    best["refined"] = ", ".join(notes) + f"; kept {best['solver']} {best['status']}, width {best['hi'] - best['lo']:.1e}"
    if q is not None:
        best["second"] = dict(obj=q["obj"], lo=q["lo"], status=q["status"], iters=q["iters"], raw_violation=q["raw_violation"])
    return best


def pair_refined(task):
    """The four solves of a cell (no records and records, at the plant's hours and at 20 hours), refined where needed."""
    import jobs
    from common import solve_logged
    from annual_design import cutoff_full, build
    import annual_design as an
    key, design, hE, hE1, opts = task
    phase = opts.get("phase", "extensions")
    try:
        P0, years, pop = build(design, hE)
        P1, _, _ = build(design, hE1)
        logs, R, notes = [], {}, {}
        for name, P, rec in (("V00", P0, False), ("Va0", P0, True), ("V01", P1, False), ("Va1", P1, True)):
            res, row = solve_logged(P, design.c if rec else 0.0, rec, f"{key}|{name}", phase, "annual/general")
            if res["hi"] - res["lo"] > WIDTH:
                res = refine(P, design.c if rec else 0.0, rec, res)
                notes[name] = res["refined"]
                row["flag"] = (row.get("flag") or "") + " | refine: " + res["refined"]
            logs.append(row)
            R[name] = res
        out = dict(key=key, design=asdict(design), T=P0.t, weight=float(np.sum(P0.weight)), pop=pop,
                   first_year=int(years[0]), last_year=int(years[-1]) + design.step - 1, refined=notes)
        for name, res in R.items():
            out[name] = dict(lo=res["lo"], hi=res["hi"], obj=res["obj"], status=res["status"],
                             scs_obj=next(r.get("second_objective") for r in logs if r["problem"].endswith("|" + name)))
            out[name].update(jobs.summaries(P0 if name.endswith("0") else P1, res, years, pop, design.step))
        if opts.get("cut", True):
            out["cut"] = cutoff_full(P0, R["V00"], f"{key}|c*") if opts.get("bisection", True) else dict(
                zip(("lp_dual", "lp_primal"), P0.cutoff(P0.gradients(R["V00"]["lam"], R["V00"]["trace"]["F_L"])[1], R["V00"]["lam"])))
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


def pool(fn, tasks, workers, label=""):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out, logs, fails, t0 = {}, [], [], time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as ex:
        futs = [ex.submit(fn, t) for t in tasks]
        for f in as_completed(futs):
            key, res, rows = f.result()
            if isinstance(res, dict) and "error" in res:
                fails.append((key, res))
                print(f"FAIL {key}: {res['error']}\n{res.get('tb', '')[-1500:]}", flush=True)
            else:
                out[key] = res
                print(f"ok {key}", flush=True)
            logs.extend(rows)
    print(f"{label}: {len(out)} of {len(tasks)} jobs in {time.time() - t0:.0f} s, {len(fails)} failed", flush=True)
    return out, logs, fails
