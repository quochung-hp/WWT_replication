"""Records held without a position: the headline cells when the firm may keep records whose positions have closed (WWT_CLOSURE=chosen).
Writes results/records_held_unused/headline.csv, headline_raw.pkl, headline_solver_log.csv and unused_records.csv.

    python solve/records_unused.py [--workers N]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--closure", default="chosen", choices=("chosen", "chosen_noreserve"))
A = ap.parse_args()
PKG = Path(__file__).resolve().parents[1]
OUT = PKG / "results" / "records_held_unused"
ENV = dict(WWT_LAW="stockflow", WWT_CLOSURE=A.closure, WWT_OUT=str(OUT), WWT_RUNS_RESULTS="benchmark/runs",
           WWT_STOCKFLOW_RESULTS="benchmark/stockflow", WWT_CELLS_RESULTS="benchmark", WWT_JOINT_SCS="0", WWT_SCS_MAX_ITERS="200000",
           PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore", PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1")
os.environ.update(ENV)
for _p in (PKG / "model", PKG / "solve"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
HOURS = (12.0, 12.5, 13.0, 13.5)


def spans(years):
    out, start, prev = [], None, None
    for y in years:
        if start is None:
            start = prev = y
        elif y == prev + 1:
            prev = y
        else:
            out.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = y
    if start is not None:
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(out)


def main():
    import pickle
    import numpy as np
    import pandas as pd
    import bench
    import jobpool
    import jobs
    import annual
    OUT.mkdir(parents=True, exist_ok=True)
    assert annual.CLOSURE == A.closure and bench.OUT.resolve() == OUT, (annual.CLOSURE, bench.OUT)
    P, _, _ = jobs.build(bench.nd("stationary"), 13.0)
    assert P.law == "stockflow" and P.closure == "chosen" and P.reserve == (A.closure == "chosen") and not P.idle, \
        (P.law, P.closure, P.reserve, P.idle)
    tasks = []
    for h in HOURS:
        tasks.append((("headline", h), bench.nd("stationary"), h, 20.0, dict(phase="headline", paths=True)))
        tasks.append((("headline_contracting", h), bench.nd("contracting"), h, 20.0, dict(phase="headline", paths=True)))
    out, log, fails = jobpool.pool(jobs.pair_job, tasks, A.workers, "records held unused")
    assert not fails, fails[:2]
    bad = {k: v for k, v in out.items() if "error" in v}
    assert not bad, {k: v["error"] for k, v in bad.items()}
    pickle.dump(out, open(OUT / "headline_raw.pkl", "wb"))
    jobpool.save_log(OUT / "headline_solver_log.csv", log)

    def four(r):
        W = r["weight"]
        V = {k: dict(lo=r[k]["lo"], hi=r[k]["hi"]) for k in ("V00", "Va0", "V01", "Va1")}
        D, G0, G1, Rg = (jobs.gain(V[x], V[y], W) for x, y in (("V01", "V00"), ("Va0", "V00"), ("Va1", "V01"), ("Va1", "Va0")))
        return dict(G=G0["ce"], D=D["ce"], R=Rg["ce"], share=100 * (G0["value"] - G1["value"]) / D["value"] if D["value"] > 1e-9 else np.nan,
                    status="|".join(r[k]["status"] for k in V))
    rows = []
    for h in HOURS:
        n, o = out[("headline", h)], out[("headline_contracting", h)]
        fn, fo = four(n), four(o)
        for row, col, a, b in (("Cutoff c*", "goods", o["cut"]["lp_dual"], n["cut"]["lp_dual"]),
                               ("Cutoff c*", "months of output", 180 * o["cut"]["lp_dual"], 180 * n["cut"]["lp_dual"]),
                               ("Cutoff c*, bisection", "goods", o["cut"].get("bisection", np.nan), n["cut"].get("bisection", np.nan)),
                               ("Value of recording, c = 0.05", "%", fo["G"], fn["G"]),
                               ("Value of added hours, no records", "%", fo["D"], fn["D"]),
                               ("Value of added hours, records", "%", fo["R"], fn["R"]),
                               ("Share removed", "%", fo["share"], fn["share"]),
                               ("Mean mastery 2025-2069, no records", "% of Q", o["V00"]["mastery_Q_window"], n["V00"]["mastery_Q_window"]),
                               ("Mean mastery 2025-2069, records", "% of Q", o["Va0"]["mastery_Q_window"], n["Va0"]["mastery_Q_window"]),
                               ("Status", "solver", fo["status"], fn["status"])):
            rows.append(dict(table="headline", row=row, hours=h, column=col, contracting=a, stationary=b,
                             difference=(b - a) if isinstance(a, float) and isinstance(b, float) else ""))
    pd.DataFrame(rows).to_csv(OUT / "headline.csv", index=False)

    U = []
    for (tab, h), r in sorted(out.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        p = pd.DataFrame([x for x in r["paths"] if x["economy"] == "Va0"])
        held = p.R + p.r
        unused = (held - p.v).clip(lower=0.0)
        share_rec = np.where(held > 1e-12, unused / held.where(held > 1e-12, 1.0), 0.0)
        j = int(np.argmax(share_rec))
        U.append(dict(continuation="stationary" if tab == "headline" else "contracting", hours=h,
                      max_unused_pct_of_records=100 * float(share_rec[j]), year_of_max=int(p.year.iloc[j]),
                      max_unused_pct_of_positions=100 * float((unused / p.Q).max()),
                      years_unused_above_1e6=spans([int(y) for y, x in zip(p.year, unused / p.Q) if x > 1e-6]),
                      records_written_years=spans([int(y) for y, x in zip(p.year, p.r) if x > 1e-6])))
    pd.DataFrame(U).to_csv(OUT / "unused_records.csv", index=False)


if __name__ == "__main__":
    main()
